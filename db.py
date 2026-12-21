"""SQLite storage shared by all scripts. WAL mode: safe against hard kills."""
import sqlite3

import config as C

EMB_DIM = 512

SCHEMA = """
CREATE TABLE IF NOT EXISTS images(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,          -- full path
    status INTEGER NOT NULL DEFAULT 0,  -- 0 pending, 1 done, 2 error, 3 duplicate (not scanned, see dup_of)
    n_faces INTEGER,
    err TEXT,
    dup_of TEXT                         -- path of the copy that was scanned instead
);
CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL, -- bbox, relative 0..1
    kps BLOB,                           -- 5 landmarks, relative, float32 x10
    det_score REAL,
    face_px REAL,                       -- sqrt(w*h) in decoded pixels
    yaw REAL,
    blur REAL,
    emb BLOB NOT NULL                   -- 512 x float32, L2-normalised
);
CREATE INDEX IF NOT EXISTS idx_faces_image ON faces(image_id);
CREATE TABLE IF NOT EXISTS clusters(
    face_id INTEGER PRIMARY KEY,
    cluster INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clusters_cluster ON clusters(cluster);
"""


def connect() -> sqlite3.Connection:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(C.DB_PATH, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    return conn
