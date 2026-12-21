"""Stage 1: find every face in PHOTO_ROOT and store its embedding in SQLite.
Resumable: re-run to continue. Pause: Ctrl+C, or create the file STOP in the project folder.
Settings live in config.py (TEST_MODE etc.)."""
import os
import random
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config as C
from db import connect
from faceengine import FaceEngine, load_rgb

SKIP_DIRS = {"$RECYCLE.BIN", "System Volume Information"}
_stop = False
progress_hook = None     # optional callable(done, total, img_per_s, faces, errors, eta_min), set by the GUI
stop_hook = None         # optional callable() -> bool, set by the GUI: True = pause now


def _request_stop(*_args) -> None:
    global _stop
    _stop = True
    print("\nStop requested - finishing the current image, saving, exiting...", flush=True)


def list_images() -> list[tuple[str, int]]:
    """(full path, size) of all candidate images: roots in config order, sorted within a root (sequential disk access)."""
    exts = C.IMAGE_EXTS | C.RAW_EXTS
    out = []
    for root in C.PHOTO_ROOTS:
        r = str(root).rstrip("\\/")
        if not os.path.isdir(r):
            print(f"  WARNING: {r} is not reachable - skipped")
            continue
        found, stack = [], [r]
        while stack:
            d = stack.pop()
            try:
                with os.scandir(d) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=False):
                            if e.name not in SKIP_DIRS:
                                stack.append(e.path)
                        elif os.path.splitext(e.name)[1].lower() in exts:
                            size = e.stat().st_size
                            if size >= C.MIN_FILE_BYTES:
                                found.append((e.path, size))
            except OSError as ex:
                print(f"  cannot read folder {d}: {ex}")
        found.sort()
        print(f"  {r}: {len(found):,} images", flush=True)
        out.extend(found)
    return out


def split_duplicates(files: list[tuple[str, int]]) -> tuple[list[str], list[tuple[str, str]]]:
    """-> (paths to scan, [(skipped path, path of the copy that stands in for it)])."""
    if not C.DEDUP:
        return [p for p, _ in files], []
    jpg_of_stem = {}
    for p, _ in files:
        if p.lower().endswith((".jpg", ".jpeg")):
            jpg_of_stem.setdefault(os.path.splitext(p)[0].lower(), p)
    seen: dict[tuple[str, int], str] = {}
    keep, dups = [], []
    for p, size in files:
        stem, ext = os.path.splitext(p)
        twin = jpg_of_stem.get(stem.lower()) if ext.lower() in C.RAW_EXTS else None   # RAW next to its JPG
        first = seen.setdefault((os.path.basename(p).lower(), size), p)               # same name + exact size
        if twin:
            dups.append((p, twin))
        elif first != p:
            dups.append((p, first))
        else:
            keep.append(p)
    return keep, dups


def register_images(conn) -> None:
    t = time.time()
    files = list_images()
    keep, dups = split_duplicates(files)
    print(f"Found {len(files):,} images in {time.time() - t:.0f}s: {len(keep):,} to scan, "
          f"{len(dups):,} duplicates skipped (same name+size, or RAW next to its JPG)")
    if C.TEST_MODE:
        if conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0:   # sample once; later runs resume it
            keep = sorted(random.Random(C.TEST_SEED).sample(keep, min(C.TEST_SAMPLE_SIZE, len(keep))))
            dups = []
        else:
            keep, dups = [], []
    conn.executemany("INSERT OR IGNORE INTO images(path) VALUES(?)", ((p,) for p in keep))
    conn.executemany("INSERT OR IGNORE INTO images(path, status, dup_of) VALUES(?, 3, ?)", dups)
    conn.commit()


def safe_load(img_id: int, path: str):
    try:
        return img_id, load_rgb(path, C.DET_LONG_SIDE), None
    except Exception as ex:  # corrupt / unsupported file: record and move on
        return img_id, None, f"{type(ex).__name__}: {ex}"[:300]


def save(conn, img_id: int, faces: list[dict] | None, err: str | None) -> int:
    if err is not None:
        conn.execute("UPDATE images SET status=2, n_faces=0, err=? WHERE id=?", (err, img_id))
        return 0
    conn.executemany(
        "INSERT INTO faces(image_id,x1,y1,x2,y2,kps,det_score,face_px,yaw,blur,emb) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        [(img_id, *map(float, f["box"]), f["kps"].tobytes(), f["det_score"], f["face_px"], f["yaw"], f["blur"],
          f["emb"].astype(np.float32).tobytes()) for f in faces])
    conn.execute("UPDATE images SET status=1, n_faces=? WHERE id=?", (len(faces), img_id))
    return len(faces)


def main() -> str:
    """-> "done" (every image handled), "paused" (stop requested) or "aborted" (systematic errors)."""
    global _stop
    _stop = False
    if C.STOP_FILE.exists():
        C.STOP_FILE.unlink()
    if threading.current_thread() is threading.main_thread():     # signals only work there (not when the GUI runs us)
        signal.signal(signal.SIGINT, _request_stop)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _request_stop)

    print(f"Run: {C.RUN_NAME}   DB: {C.DB_PATH}")
    conn = connect()
    register_images(conn)
    pending = conn.execute("SELECT id, path FROM images WHERE status=0 ORDER BY path").fetchall()
    total = conn.execute("SELECT COUNT(*) FROM images WHERE status<>3").fetchone()[0]
    done0 = total - len(pending)
    print(f"{total:,} images registered, {done0:,} already done, {len(pending):,} to do")
    if not pending:
        print("Nothing to do.")
        return "done"

    engine = FaceEngine()
    det_p, rec_p = engine.providers()
    print(f"Providers: detector={det_p[0]}  recognizer={rec_p[0]}")
    if "CUDAExecutionProvider" not in det_p + rec_p:
        print("WARNING: running on CPU - this will be slow.")

    t0 = last = time.time()
    n_done = n_faces = n_err = 0
    aborted = False
    err_ids: list[int] = []                  # current run of consecutive errors
    it = iter(pending)
    inflight: deque = deque()
    with ThreadPoolExecutor(C.DECODE_THREADS) as pool:
        def submit_next() -> None:
            nxt = next(it, None)
            if nxt is not None:
                inflight.append(pool.submit(safe_load, *nxt))

        for _ in range(C.PREFETCH):
            submit_next()
        while inflight:
            if _stop or C.STOP_FILE.exists() or (stop_hook and stop_hook()):
                break
            img_id, rgb, err = inflight.popleft().result()
            submit_next()
            faces = None
            engine_err = False
            if err is None:
                try:
                    faces = engine.analyze(rgb)
                except Exception as ex:
                    err = f"{type(ex).__name__}: {ex}"[:300]
                    engine_err = True
            n_faces += save(conn, img_id, faces, err)
            n_done += 1
            if err is not None:
                n_err += 1
                err_ids.append(img_id)
                if len(err_ids) >= C.MAX_CONSECUTIVE_ERRORS:
                    gone = [str(r) for r in C.PHOTO_ROOTS if not os.path.isdir(r)]
                    if engine_err or gone or not err.startswith("UnidentifiedImageError"):
                        # looks systematic (GPU/model, source offline, I/O error): undo the error marks so they are retried
                        conn.executemany("UPDATE images SET status=0, err=NULL WHERE id=?", [(i,) for i in err_ids])
                        print(f"Aborting: {len(err_ids)} errors in a row"
                              + (f", unreachable: {', '.join(gone)}" if gone else "") + f". Last: {err}")
                        aborted = True
                        break
                    err_ids.clear()          # a run of damaged files, every source still reachable: carry on
            else:
                err_ids.clear()
            if n_done % C.COMMIT_EVERY == 0:
                conn.commit()
            if time.time() - last >= 5:
                last = time.time()
                rate = n_done / (last - t0)
                eta = (len(pending) - n_done) / rate if rate else 0
                print(f"  {done0 + n_done:,}/{total:,} ({100 * (done0 + n_done) / total:.1f}%)  {rate:.1f} img/s  "
                      f"faces {n_faces:,}  errors {n_err}  ETA {eta / 60:.0f} min", flush=True)
                if progress_hook:
                    progress_hook(done0 + n_done, total, rate, n_faces, n_err, eta / 60)
        for fut in inflight:
            fut.cancel()
    conn.commit()
    left = conn.execute("SELECT COUNT(*) FROM images WHERE status=0").fetchone()[0]
    print(f"Saved. This run: {n_done:,} images, {n_faces:,} faces, {n_err} errors, "
          f"{(time.time() - t0) / 60:.1f} min. Remaining: {left:,}" + ("  (re-run scan.py to continue)" if left else "  - scan complete"))
    C.STOP_FILE.unlink(missing_ok=True)
    return "aborted" if aborted else "paused" if left else "done"


if __name__ == "__main__":
    main()
