"""Stage 3: score every stored face against your dad and export the photos.
Reference = faces of config.CLUSTER_IDS (from cluster.py) and/or photos in config.REFERENCE_DIR.
Each exported file starts with its match score (e.g. 0.834_IMG_1234.jpg); matches.csv has scores + tiers.
In Explorer: sort by Name, descending -> most certain first; stop where it gets bad."""
import csv
import os
import shutil
import time
from pathlib import Path

import numpy as np

import config as C
from db import EMB_DIM, connect
from faceengine import FaceEngine, load_rgb


def _unit_mean(e: np.ndarray) -> np.ndarray:
    c = e.mean(0)
    return c / np.linalg.norm(c)


def gallery_from_clusters(conn) -> np.ndarray:
    parts = []
    for cid in C.CLUSTER_IDS:
        rows = conn.execute("SELECT f.emb FROM faces f JOIN clusters c ON c.face_id=f.id WHERE c.cluster=?", (cid,)).fetchall()
        if not rows:
            print(f"  cluster {cid}: not found (re-run cluster.py? ids change when clustering is re-run)")
            continue
        e = np.frombuffer(b"".join(r[0] for r in rows), np.float32).reshape(-1, EMB_DIM)
        s = e @ _unit_mean(e)
        parts.append(e[s >= np.percentile(s, 10)])           # drop the least typical 10% (possible impurities)
        print(f"  cluster {cid}: {len(rows)} faces, {len(parts[-1])} used")
    if not parts:
        return np.zeros((0, EMB_DIM), np.float32)
    g = np.concatenate(parts)
    if len(g) > C.GALLERY_MAX:
        g = g[np.random.default_rng(0).choice(len(g), C.GALLERY_MAX, replace=False)]
    return g


def gallery_from_reference() -> np.ndarray:
    files = [p for p in C.REFERENCE_DIR.rglob("*") if p.suffix.lower() in C.IMAGE_EXTS] if C.REFERENCE_DIR.exists() else []
    if not files:
        return np.zeros((0, EMB_DIM), np.float32)
    engine = FaceEngine()
    embs = []
    for p in files:
        faces = engine.analyze(load_rgb(p, C.DET_LONG_SIDE))
        if not faces:
            print(f"  reference {p.name}: no face found, skipped")
            continue
        if len(faces) > 1:
            print(f"  reference {p.name}: {len(faces)} faces, using the largest - crop the photo if that is wrong")
        embs.append(max(faces, key=lambda f: f["face_px"])["emb"])
    print(f"  reference photos: {len(embs)}/{len(files)} usable")
    return np.stack(embs) if embs else np.zeros((0, EMB_DIM), np.float32)


def score_images(conn, gallery: np.ndarray):
    cur = conn.execute("SELECT id, image_id, emb, face_px, det_score FROM faces WHERE det_score>=? AND face_px>=?",
                       (C.MATCH_MIN_DET_SCORE, C.MATCH_MIN_FACE_PX))
    rows = cur.fetchall()
    fid = np.array([r[0] for r in rows], np.int64)
    img = np.array([r[1] for r in rows], np.int64)
    emb = np.frombuffer(b"".join(r[2] for r in rows), np.float32).reshape(-1, EMB_DIM)
    px = np.array([r[3] for r in rows], np.float32)
    det = np.array([r[4] for r in rows], np.float32)
    k = min(C.TOPK, len(gallery))
    score = np.empty(len(emb), np.float32)
    for i in range(0, len(emb), 20000):
        s = emb[i:i + 20000] @ gallery.T
        s[s > 0.999] = -1.0                                  # a gallery face must not vouch for itself
        score[i:i + 20000] = np.partition(s, s.shape[1] - k, axis=1)[:, -k:].mean(1)
    uniq, inv = np.unique(img, return_inverse=True)
    best = np.full(len(uniq), -1.0, np.float32)
    np.maximum.at(best, inv, score)
    # the face that produced the best score (for px/det columns)
    is_best = score >= best[inv] - 1e-9
    first = {}
    for j in np.flatnonzero(is_best):
        first.setdefault(int(img[j]), j)
    return uniq, best, {i: (float(px[j]), float(det[j])) for i, j in first.items()}


def tier(s: float) -> str:
    return "sure" if s >= C.SURE_SIM else "likely" if s >= C.LIKELY_SIM else "weak"


def place(src, dst) -> None:
    if C.EXPORT_MODE == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main() -> Path | None:
    """-> the output folder, or None if nothing was exported (no reference faces / folder not empty)."""
    t0 = time.time()
    conn = connect()
    print("Building reference gallery:")
    parts = [gallery_from_clusters(conn)]
    if C.USE_REFERENCE_IMAGES:
        parts.append(gallery_from_reference())
    gallery = np.concatenate(parts)
    if len(gallery) == 0:
        print("No reference faces. Put cluster ids into config.CLUSTER_IDS and/or photos into "
              f"{C.REFERENCE_DIR}, then re-run.")
        return None
    print(f"Gallery: {len(gallery)} faces")

    out_dir = C.OUT_DIR / C.PERSON_NAME
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"{out_dir} already exists and is not empty. Rename/delete it or change PERSON_NAME - nothing was overwritten.")
        return None

    img_ids, best, extra = score_images(conn, gallery)
    order = np.argsort(-best)
    paths = dict(conn.execute("SELECT id, path FROM images WHERE id IN (SELECT DISTINCT image_id FROM faces)"))
    dup_of = dict(conn.execute("SELECT path, dup_of FROM images WHERE status=3"))
    also: dict[str, list[str]] = {}                          # scanned photo -> its skipped duplicate copies
    for p, of in dup_of.items():
        while of in dup_of:                                  # RAW -> its JPG -> first copy
            of = dup_of[of]
        also.setdefault(of, []).append(p)
    hist = np.histogram(best, bins=np.arange(0.0, 1.0001, 0.05))[0]
    print("Photos by best-match score:")
    for lo, n in zip(np.arange(0.0, 1.0, 0.05), hist):
        if lo >= 0.25 and n:
            print(f"  {lo:.2f}-{lo + 0.05:.2f}: {n:6d} {'#' * min(60, int(n / max(1, hist.max()) * 60))}")

    out_dir.mkdir(parents=True, exist_ok=True)
    used, n_out, counts = set(), 0, {"sure": 0, "likely": 0, "weak": 0}
    with open(out_dir / "matches.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["score", "tier", "exported_file", "original_path", "face_px", "det_score", "also_at"])
        for j in order:
            s = float(best[j])
            if s < C.EXPORT_MIN_SIM:
                break
            rel = paths[int(img_ids[j])]
            src = rel
            name = f"{s:.3f}_{os.path.basename(rel)}"[:200]
            stem, ext = os.path.splitext(name)
            n = 1
            while name.lower() in used:
                n += 1
                name = f"{stem}_{n}{ext}"
            used.add(name.lower())
            if C.EXPORT_MODE != "list":
                try:
                    place(src, out_dir / name)
                except OSError as ex:
                    print(f"  skipped {rel}: {ex}")
                    continue
            px, det = extra.get(int(img_ids[j]), (0.0, 0.0))
            w.writerow([f"{s:.3f}", tier(s), name, str(src), f"{px:.0f}", f"{det:.2f}", " | ".join(also.get(rel, []))])
            counts[tier(s)] += 1
            n_out += 1
    print(f"Exported {n_out:,} photos to {out_dir}  {counts}  ({time.time() - t0:.0f}s)")
    print("Explorer: sort by Name, descending -> best matches first. matches.csv has the details.")
    return out_dir


if __name__ == "__main__":
    main()
