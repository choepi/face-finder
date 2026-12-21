"""Glue between the GUI and the scripts (no tkinter here).
Stage A  prepare():       models -> scan photos -> group faces into people (preview pictures)
Stage B  export_people(): copy the photos of the people the user picked, best match first.
Also used by the headless self-test (see app.py). Everything runs locally; only the one-time model
download touches the network."""
import ctypes
import hashlib
import os
import re
import shutil
import sys
import threading
import traceback
import urllib.error
import warnings
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import config as C

QUALITY = {"Fast": 960, "Balanced (recommended)": 1280, "Thorough": 1600}          # photo is decoded to this long side
STRICTNESS = {"Only very sure": 0.60, "Sure and likely (recommended)": 0.45, "Also uncertain ones": 0.35}
PEOPLE_SHOWN = 60                      # the biggest groups are offered in the "who is it?" window
PREVIEW_COLS, PREVIEW_ROWS, PREVIEW_TILE, PREVIEW_HEAD = 4, 2, 100, 30     # head = header strip of a contact sheet

_pause = threading.Event()


def weak_cpu() -> bool:
    return (os.cpu_count() or 4) <= 4


def total_ram_gb() -> float:
    class MemStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong), ("total_virt", ctypes.c_ulonglong),
                    ("avail_virt", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]
    st = MemStatus()
    st.length = ctypes.sizeof(MemStatus)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return st.total_phys / 2 ** 30
    except (AttributeError, OSError):
        pass
    return 16.0


def default_quality() -> str:
    return "Fast" if weak_cpu() else "Balanced (recommended)"


class UserError(Exception):
    """A problem the user can understand and fix; the message is shown as is."""


@dataclass
class Settings:
    photo_dirs: list[str] = field(default_factory=list)
    out_dir: str = ""
    quality: str = field(default_factory=default_quality)
    strictness: str = "Sure and likely (recommended)"


@dataclass
class Person:
    cluster_id: int
    faces: int
    photos: int
    preview: Path                       # contact sheet; the top PREVIEW_HEAD pixels are a text header


def app_home() -> Path:
    """Where the models and the last settings live (FACEFINDER_HOME overrides, for tests)."""
    env = os.environ.get("FACEFINDER_HOME")
    return Path(env) if env else Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "FaceFinder"


def request_pause() -> None:
    _pause.set()


def _unique_result_name(out: Path) -> str:
    name, n = "Found photos", 1
    while (out / name).exists() and any((out / name).iterdir()):
        n += 1
        name = f"Found photos ({n})"
    return name


def configure(s: Settings) -> Path:
    """Point the scripts' config at this run. -> the work folder (database, log, previews)."""
    out = Path(s.out_dir)
    # one database per (photo folders, quality): same choice = resume, anything else = fresh scan
    key = hashlib.sha1(("|".join(sorted(os.path.normcase(os.path.abspath(p)) for p in s.photo_dirs))
                        + f"|{QUALITY[s.quality]}").encode()).hexdigest()[:8]
    work = out / "FaceFinder data"
    work.mkdir(parents=True, exist_ok=True)
    C.PHOTO_ROOTS = [Path(p) for p in s.photo_dirs]
    C.MODEL_DIR = app_home() / "models"
    C.DATA_DIR = work
    C.RUN_NAME = key
    C.TEST_MODE = False
    C.DB_PATH = work / f"scan_{key}.db"
    C.STOP_FILE = work / "STOP"
    C.OUT_DIR = out
    C.CLUSTER_IDS = []
    C.USE_REFERENCE_IMAGES = False
    C.DET_LONG_SIDE = QUALITY[s.quality]
    C.EXPORT_MIN_SIM = STRICTNESS[s.strictness]
    C.SHEET_COLS, C.SHEET_ROWS, C.SHEET_TILE, C.SHEETS_MAX = PREVIEW_COLS, PREVIEW_ROWS, PREVIEW_TILE, PEOPLE_SHOWN
    # old laptops: few decoder threads (the model needs the cores), few decoded photos in memory, save often
    C.DECODE_THREADS = max(2, min(10, (os.cpu_count() or 4) // 2))
    C.PREFETCH = max(8, 4 * C.DECODE_THREADS)
    C.COMMIT_EVERY = 50
    C.ORT_SPINNING = False
    C.ORT_LOW_MEMORY = total_ram_gb() <= 8.5          # ~250 MB less RAM for ~15% speed
    return work


class _Sink:
    """Replaces stdout/stderr: every print goes to the log file and to the GUI."""
    def __init__(self, path: Path, callback) -> None:
        self.fh = open(path, "a", encoding="utf-8", buffering=1)
        self.callback = callback

    def write(self, text: str) -> int:
        if text:
            self.fh.write(text)
            if self.callback:
                self.callback(text)
        return len(text)

    def flush(self) -> None:
        self.fh.flush()

    def isatty(self) -> bool:
        return False


@contextmanager
def captured(path: Path, callback):
    sink, old = _Sink(path, callback), (sys.stdout, sys.stderr)
    sys.stdout = sys.stderr = sink
    try:
        yield
    finally:
        sys.stdout, sys.stderr = old
        sink.fh.close()


def check_settings(s: Settings) -> None:
    if not s.photo_dirs:
        raise UserError("Please add at least one folder with your photos.")
    for p in s.photo_dirs:
        if not os.path.isdir(p):
            raise UserError(f"This photo folder cannot be found (is the drive or network folder connected?):\n{p}")
    if not s.out_dir:
        raise UserError("Please choose where the results should be saved.")
    out = os.path.normcase(os.path.abspath(s.out_dir))
    for p in s.photo_dirs:
        root = os.path.normcase(os.path.abspath(p))
        if out == root or out.startswith(root.rstrip("\\/") + os.sep):
            raise UserError("The results folder must not be inside a photo folder (the copies would be scanned too). "
                            "Please choose another place, for example your Desktop.")


def _guarded(work: Path, on_text, fn):
    """Run fn() with output captured to the log; turn unexpected crashes into a readable UserError."""
    with captured(work / "log.txt", on_text):
        try:
            return fn()
        except UserError:
            raise
        except Exception as ex:
            traceback.print_exc()
            raise UserError(f"Something unexpected went wrong ({type(ex).__name__}: {ex}).\n"
                            f"Details are saved in {work / 'log.txt'}") from ex


# ---------------------------------------------------------------------- stage A
def prepare(s: Settings, on_phase=None, on_progress=None, on_text=None) -> tuple[str, list[Person]]:
    """-> ("paused", []) or ("choose", people). Re-running with the same photo folders resumes the scan."""
    warnings.filterwarnings("ignore")
    _pause.clear()
    check_settings(s)
    work = configure(s)
    return _guarded(work, on_text, lambda: _prepare(s, work, on_phase or (lambda _t: None), on_progress))


def _prepare(s: Settings, work: Path, phase, on_progress) -> tuple[str, list[Person]]:
    import cluster
    import download_models
    import scan
    scan.progress_hook = on_progress
    scan.stop_hook = _pause.is_set
    print(f"--- {len(s.photo_dirs)} photo folder(s), quality {s.quality}, results to {s.out_dir}")

    if not all((C.MODEL_DIR / n).exists() for n in download_models.NEEDED):
        phase("Downloading the face models (one time, about 290 MB)...")
        try:
            download_models.main()
        except (urllib.error.URLError, zipfile.BadZipFile, OSError) as ex:
            for f in C.MODEL_DIR.glob("buffalo_l.zip"):
                f.unlink(missing_ok=True)
            raise UserError("The face models could not be downloaded. Please check your internet connection "
                            f"and try again.\n({type(ex).__name__}: {ex})") from ex
    if _pause.is_set():
        return "paused", []

    phase("Looking at your photos...")
    status = scan.main()
    if status == "aborted":
        raise UserError("The scan stopped because many photos in a row could not be read - maybe a drive or "
                        "network folder was disconnected. Reconnect it and press Start to continue where it stopped.")
    if status == "paused":
        return "paused", []

    phase("Sorting the faces into people...")
    shutil.rmtree(work / "clusters", ignore_errors=True)       # previews of an earlier run (ranks may have changed)
    C.OUT_DIR = work                                            # cluster.py writes <OUT_DIR>/clusters/*.jpg
    try:
        cluster.main()
    finally:
        C.OUT_DIR = Path(s.out_dir)
    people = list_people(work / "clusters")
    if not people:
        raise UserError("No faces were found in these photos, or too few to tell people apart. "
                        "Please check that you chose the right folders.")
    return "choose", people


def list_people(folder: Path) -> list[Person]:
    people = []
    for f in sorted(folder.glob("rank*_cluster*_faces*_photos*.jpg")) if folder.exists() else []:
        m = re.fullmatch(r"rank\d+_cluster(\d+)_faces(\d+)_photos(\d+)\.jpg", f.name)
        if m:
            people.append(Person(int(m[1]), int(m[2]), int(m[3]), f))
    return people


# ---------------------------------------------------------------------- stage B
def export_people(s: Settings, cluster_ids: list[int], on_phase=None, on_text=None) -> tuple[Path, int]:
    """Copy every photo that matches the chosen people. -> (result folder, number of photos)."""
    warnings.filterwarnings("ignore")
    check_settings(s)
    work = configure(s)
    return _guarded(work, on_text, lambda: _export(s, cluster_ids, on_phase or (lambda _t: None)))


def _export(s: Settings, cluster_ids: list[int], phase) -> tuple[Path, int]:
    import export
    phase("Copying the matching photos...")
    C.CLUSTER_IDS = list(cluster_ids)
    C.PERSON_NAME = _unique_result_name(Path(s.out_dir))
    result = export.main()
    if result is None:
        raise UserError("The results could not be written. See the details below.")
    return result, sum(1 for p in result.iterdir() if p.suffix.lower() != ".csv")
