"""Stage 2: group the stored faces into 'persons' (clusters) and write one contact sheet per big cluster.
Open OUT_DIR/clusters, find the sheet(s) showing your dad, note the cluster id(s) in the file name,
put them into config.CLUSTER_IDS. Takes seconds to minutes; the DB is not changed except the clusters table."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import config as C
from db import EMB_DIM, connect
from faceengine import load_rgb


def load_core(conn):
    cur = conn.execute("SELECT id, emb FROM faces WHERE det_score>=? AND face_px>=? AND ABS(yaw)<=? AND blur>=?",
                       (C.MIN_DET_SCORE, C.MIN_FACE_PX, C.MAX_ABS_YAW, C.MIN_BLUR))
    ids, blobs = [], []
    for fid, blob in cur:
        ids.append(fid)
        blobs.append(blob)
    if not ids:
        return np.zeros(0, np.int64), np.zeros((0, EMB_DIM), np.float32)
    return np.array(ids, np.int64), np.frombuffer(b"".join(blobs), np.float32).reshape(-1, EMB_DIM)


def knn(emb: np.ndarray, k: int, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Exact k nearest neighbours (each face itself included) of unit vectors by cosine. -> idx (n,k), sim (n,k).
    Plain numpy: brute force in chunks, so no scikit-learn is needed (keeps the exe small)."""
    n = len(emb)
    idx = np.empty((n, k), np.int32)
    sim = np.empty((n, k), np.float32)
    for i in range(0, n, chunk):
        s = emb[i:i + chunk] @ emb.T
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        idx[i:i + chunk] = part
        sim[i:i + chunk] = np.take_along_axis(s, part, axis=1)
    return idx, sim


def mutual_knn_graph(emb: np.ndarray) -> sparse.csr_matrix:
    """Symmetric sparse graph: edge i-j if both are in each other's K nearest AND cosine >= LINK_SIM."""
    n = len(emb)
    k = min(C.KNN_K + 1, n)
    idx, sim = knn(emb, k)
    rows = np.repeat(np.arange(n), k)
    cols, w = idx.ravel(), sim.ravel()
    ok = (rows != cols) & (w >= C.LINK_SIM)
    a = sparse.csr_matrix((w[ok], (rows[ok], cols[ok])), shape=(n, n))
    m = a.minimum(a.T).tocsr()
    m.eliminate_zeros()
    return m


def components(graph: sparse.csr_matrix, min_sim: float) -> np.ndarray:
    coo = graph.tocoo()
    keep = coo.data >= min_sim
    g = sparse.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=graph.shape)
    return connected_components(g, directed=False)[1]


def split_groups(labels: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, bounds)


def refine(members: np.ndarray, emb: np.ndarray, graph: sparse.csr_matrix) -> list[np.ndarray]:
    """Re-split clusters that look like two people glued together (low coherence) with a stricter link threshold."""
    out, stack = [], [(members, C.LINK_SIM)]
    while stack:
        mem, t = stack.pop()
        if len(mem) < C.MIN_CLUSTER_FACES:
            continue
        cen = emb[mem].mean(0)
        cen /= np.linalg.norm(cen)
        coherent = (len(mem) < C.COHERENCE_CHECK_MIN or t >= C.LINK_SIM_MAX
                    or np.percentile(emb[mem] @ cen, 10) >= C.COHERENCE_MIN)
        if coherent:
            out.append(mem)
            continue
        sub = graph[mem][:, mem]
        lab = components(sub, t + C.LINK_SIM_STEP)
        for g in split_groups(lab):
            stack.append((mem[g], t + C.LINK_SIM_STEP))
    return out


def make_sheet(cid: int, rank: int, face_rows: list, n_faces: int, n_photos: int) -> None:
    """face_rows: [(rel_path, x1, y1, x2, y2), ...] ordered typical -> atypical."""
    by_img: dict[str, list[int]] = {}
    for i, r in enumerate(face_rows):
        by_img.setdefault(r[0], []).append(i)
    tiles: list[Image.Image | None] = [None] * len(face_rows)

    def work(item):
        rel, idxs = item
        try:
            rgb = load_rgb(rel, C.DET_LONG_SIDE)
        except Exception:
            return
        h, w = rgb.shape[:2]
        img = Image.fromarray(rgb)
        for i in idxs:
            _, x1, y1, x2, y2 = face_rows[i]
            cx, cy, side = (x1 + x2) * w / 2, (y1 + y2) * h / 2, max((x2 - x1) * w, (y2 - y1) * h) * 1.6
            tiles[i] = img.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
                                ).resize((C.SHEET_TILE, C.SHEET_TILE), Image.BICUBIC)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(work, by_img.items()))
    head = 30
    sheet = Image.new("RGB", (C.SHEET_COLS * C.SHEET_TILE, head + C.SHEET_ROWS * C.SHEET_TILE), (24, 24, 24))
    ImageDraw.Draw(sheet).text((8, 5), f"cluster {cid}   faces {n_faces}   photos {n_photos}   "
                               f"(left->right, top->bottom: typical -> atypical)",
                               fill=(235, 235, 235), font=ImageFont.load_default(size=16))
    for i, t in enumerate(tiles):
        if t is not None:
            sheet.paste(t, ((i % C.SHEET_COLS) * C.SHEET_TILE, head + (i // C.SHEET_COLS) * C.SHEET_TILE))
    out = C.OUT_DIR / "clusters"
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / f"rank{rank:03d}_cluster{cid:05d}_faces{n_faces}_photos{n_photos}.jpg", quality=88)


def main() -> None:
    t0 = time.time()
    conn = connect()
    n_all = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    ids, emb = load_core(conn)
    print(f"{n_all:,} faces stored, {len(ids):,} pass the quality filter (core)")
    if len(ids) < C.MIN_CLUSTER_FACES:
        print("Not enough faces - run scan.py first.")
        return

    graph = mutual_knn_graph(emb)
    print(f"kNN graph: {graph.nnz // 2:,} mutual links  ({time.time() - t0:.0f}s)")
    clusters = []
    for g in split_groups(components(graph, C.LINK_SIM)):
        if len(g) >= C.MIN_CLUSTER_FACES:
            clusters.extend(refine(g, emb, graph))
    clusters.sort(key=len, reverse=True)

    conn.execute("DELETE FROM clusters")
    conn.executemany("INSERT INTO clusters(face_id, cluster) VALUES(?,?)",
                     ((int(ids[i]), cid) for cid, mem in enumerate(clusters, 1) for i in mem))
    conn.commit()
    clustered = sum(len(m) for m in clusters)
    print(f"{len(clusters):,} clusters, {clustered:,} faces clustered ({100 * clustered / len(ids):.0f}% of core), "
          f"{len(ids) - clustered:,} noise. Largest: {[len(m) for m in clusters[:12]]}")

    # contact sheets for the biggest clusters
    img_of = dict(conn.execute("SELECT id, image_id FROM faces"))
    for rank, mem in enumerate(clusters[:C.SHEETS_MAX], 1):
        cen = emb[mem].mean(0)
        cen /= np.linalg.norm(cen)
        order = mem[np.argsort(-(emb[mem] @ cen))]
        pick = order[np.unique(np.linspace(0, len(order) - 1, C.SHEET_COLS * C.SHEET_ROWS).astype(int))]
        fids = [int(ids[i]) for i in pick]
        q = ",".join("?" * len(fids))
        meta = {r[0]: r[1:] for r in conn.execute(
            f"SELECT f.id, i.path, f.x1, f.y1, f.x2, f.y2 FROM faces f JOIN images i ON i.id=f.image_id WHERE f.id IN ({q})", fids)}
        n_photos = len({img_of[int(ids[i])] for i in mem})
        make_sheet(rank, rank, [meta[f] for f in fids], len(mem), n_photos)
        if rank % 25 == 0:
            print(f"  sheets {rank}/{min(C.SHEETS_MAX, len(clusters))}", flush=True)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Contact sheets: {C.OUT_DIR / 'clusters'}")
    print("Cluster id = the number after 'cluster' in the file name (it equals the rank).")


if __name__ == "__main__":
    main()
