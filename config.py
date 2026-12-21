"""User-editable settings. Everything runs locally; no code here touches the network
(only download_models.py fetches the two model files, once)."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- paths
# Personal settings (photo folders, output folder, cluster ids, ...) go into config_local.py (git-ignored): every
# name defined there overrides the default here. The GUI (app.py) sets its own values at runtime.
PHOTO_ROOTS: list = []                   # read-only: originals are never modified or moved; e.g. [Path(r"D:\Photos")]
OUT_ROOT = PROJECT_DIR / "output"        # contact sheets + exported photos (keep outside the photo folders)
DATA_DIR = PROJECT_DIR / "data"          # SQLite DBs with faces + embeddings (SSD)
MODEL_DIR = PROJECT_DIR / "models"
REFERENCE_DIR = PROJECT_DIR / "reference" / "dad"   # optional: sample photos of the person

# ---------------------------------------------------------------- test mode
# True  -> random sample of TEST_SAMPLE_SIZE photos, separate DB, output in OUT_ROOT/test
# False -> all photos, DB data/faces_full.db, output in OUT_ROOT/full
TEST_MODE = False
TEST_SAMPLE_SIZE = 3000
TEST_SEED = 42

# ---------------------------------------------------------------- scan.py
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff"}
RAW_EXTS = {".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".dng", ".orf", ".rw2", ".pef", ".srw"}   # decoded with rawpy
DEDUP = True                             # scan one copy of files with same name+size, and skip a RAW when a same-name JPG sits next to it
MIN_FILE_BYTES = 20_000                  # skip thumbnails / icons
DET_LONG_SIDE = 1600                     # photos are decoded to this long side; faces are detected on it
DET_THRESH = 0.5                         # SCRFD score threshold
NMS_THRESH = 0.4
MIN_FACE_STORE_PX = 24                   # faces smaller than this (in decoded px) are not stored
FLIP_TTA = True                          # embed image + mirrored image, average (slightly more accurate)
DECODE_THREADS = 10                      # parallel JPEG/HEIC decoding
PREFETCH = 48                            # decoded images kept ready for the GPU
ORT_LOW_MEMORY = False                   # True = much less RAM (no memory arena / allocation plans), for PCs with 4-8 GB
ORT_SPINNING = True                     # False = idle ONNX threads sleep (better on weak CPUs where decoding shares the cores)
COMMIT_EVERY = 200                      # images per DB commit (= max work lost on a hard kill)
MAX_CONSECUTIVE_ERRORS = 20             # after this many errors in a row: abort only if a source is unreachable or GPU/IO fails (damaged files alone do not abort)

# ---------------------------------------------------------------- cluster.py
# "core" faces = good enough to build clusters from
MIN_DET_SCORE = 0.60
MIN_FACE_PX = 40
MAX_ABS_YAW = 0.45                       # nose offset / eye distance; ~0 frontal, >0.5 strong profile
MIN_BLUR = 0.0                           # Laplacian variance of the aligned crop; raise if blurry faces pollute clusters
KNN_K = 30
LINK_SIM = 0.50                          # cosine similarity needed for two faces to be linked (mutual kNN)
COHERENCE_MIN = 0.35                     # a cluster whose 10th-percentile sim-to-centroid is below this is re-split
COHERENCE_CHECK_MIN = 30                 # only check clusters at least this big
LINK_SIM_MAX = 0.80
LINK_SIM_STEP = 0.04
MIN_CLUSTER_FACES = 5                    # smaller groups are dropped as noise
SHEETS_MAX = 150                         # contact sheets for the N largest clusters
SHEET_COLS, SHEET_ROWS, SHEET_TILE = 6, 4, 128

# ---------------------------------------------------------------- export.py
PERSON_NAME = "Person"                   # output folder: OUT_DIR / PERSON_NAME
CLUSTER_IDS: list[int] = []              # cluster ids (from the contact-sheet file names) that show the person
USE_REFERENCE_IMAGES = True              # also use photos in REFERENCE_DIR (if any)
GALLERY_MAX = 300                        # max faces from clusters used as reference gallery
TOPK = 5                                 # score = mean of the TOPK highest similarities to the gallery
EXPORT_MIN_SIM = 0.30                    # photos scoring below this are not exported (set low on purpose: you see where it gets bad)
SURE_SIM = 0.60                          # tier "sure"   (score >= this); test: 14/14 correct
LIKELY_SIM = 0.45                        # tier "likely" (score >= this), below it: tier "weak" (test: 1 of 9 was him)
MATCH_MIN_DET_SCORE = 0.50
MATCH_MIN_FACE_PX = 32
EXPORT_MODE = "copy"                     # "copy" | "hardlink" (same NTFS volume, no extra space) | "list" (CSV only)

# ---------------------------------------------------------------- personal overrides, then derived paths
try:
    from config_local import *           # noqa: F401,F403  (optional, git-ignored)
except ImportError:
    pass

RUN_NAME = "test" if TEST_MODE else "full"
DB_PATH = DATA_DIR / f"faces_{RUN_NAME}.db"
OUT_DIR = OUT_ROOT / RUN_NAME
STOP_FILE = PROJECT_DIR / "STOP"         # create this file to pause scan.py gracefully
