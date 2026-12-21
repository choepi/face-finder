"""Local face detection (SCRFD det_10g) + embedding (ArcFace w600k_r50) with ONNX Runtime.
Same models as InsightFace 'buffalo_l', re-implemented here so no C++ build tools are needed."""
import os

import cv2
import numpy as np
import onnxruntime as ort
import pillow_heif
import rawpy
from PIL import Image, ImageFile, ImageOps

import config as C

pillow_heif.register_heif_opener()
ImageFile.LOAD_TRUNCATED_IMAGES = True   # partly damaged JPEGs still contain usable faces
Image.MAX_IMAGE_PIXELS = 500_000_000     # own photos; avoid false "decompression bomb" errors on panoramas

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
STRIDES = (8, 16, 32)


def _load_raw(path, long_side: int) -> np.ndarray:
    """Camera RAW: half-size demosaic (fast, ~3000 px), orientation applied by LibRaw."""
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
    im = Image.fromarray(rgb)
    w, h = im.size
    s = long_side / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    return np.asarray(im)


def load_rgb(path, long_side: int) -> np.ndarray:
    """Decode to RGB uint8 with EXIF rotation applied, long side <= long_side. JPEG uses fast reduced-size decode."""
    if os.path.splitext(str(path))[1].lower() in C.RAW_EXTS:
        return _load_raw(path, long_side)
    with Image.open(path) as im:
        w, h = im.size
        s = long_side / max(w, h)
        if s < 1:
            im.draft("RGB", (max(1, round(w * s)), max(1, round(h * s))))   # no-op for non-JPEG
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = long_side / max(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        return np.asarray(im)


def _umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 similarity transform (scale+rotation+translation) mapping src -> dst, least squares."""
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = (sc ** 2).sum() / n
    u, s, vt = np.linalg.svd(dc.T @ sc / n)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1
    r = u @ np.diag(d) @ vt
    scale = (s * d).sum() / var_s
    m = np.zeros((2, 3), np.float32)
    m[:, :2] = scale * r
    m[:, 2] = mu_d - scale * (r @ mu_s)
    return m


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        iw = np.maximum(0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= thr]
    return keep


def _session(path) -> ort.InferenceSession:
    ort.preload_dlls()                    # finds the CUDA/cuDNN DLLs installed via pip
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if not C.ORT_SPINNING:                # idle worker threads sleep instead of busy-waiting: matters on few-core CPUs
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if C.ORT_LOW_MEMORY:                  # photos have many different sizes: cached allocation plans/arenas per size bloat RAM
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
    providers =[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class FaceEngine:
    def __init__(self) -> None:
        self.det = _session(C.MODEL_DIR / "det_10g.onnx")
        self.rec = _session(C.MODEL_DIR / "w600k_r50.onnx")
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [o.name for o in self.det.get_outputs()]
        self.rec_in = self.rec.get_inputs()[0].name
        self._centers_cache: dict = {}

    def providers(self) -> tuple[list[str], list[str]]:
        return self.det.get_providers(), self.rec.get_providers()

    def _centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        if key not in self._centers_cache:
            c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            c = (c * stride).reshape(-1, 2)
            self._centers_cache[key] = np.stack([c, c], axis=1).reshape(-1, 2)   # 2 anchors per cell
        return self._centers_cache[key]

    def detect(self, rgb: np.ndarray):
        """-> boxes (n,4) x1y1x2y2, scores (n,), kps (n,5,2) in pixel coords of rgb."""
        h, w = rgb.shape[:2]
        hh, ww = -(-h // 32) * 32, -(-w // 32) * 32
        canvas = np.zeros((hh, ww, 3), np.uint8)
        canvas[:h, :w] = rgb
        blob = np.ascontiguousarray(((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None])
        outs = self.det.run(self.det_out, {self.det_in: blob})
        boxes, scores, kpss = [], [], []
        for i, stride in enumerate(STRIDES):
            sc = outs[i].reshape(-1)
            keep = np.where(sc >= C.DET_THRESH)[0]
            if keep.size == 0:
                continue
            ctr = self._centers(hh // stride, ww // stride, stride)[keep]
            bp = outs[i + 3].reshape(-1, 4)[keep] * stride
            kp = outs[i + 6].reshape(-1, 10)[keep] * stride
            boxes.append(np.stack([ctr[:, 0] - bp[:, 0], ctr[:, 1] - bp[:, 1],
                                   ctr[:, 0] + bp[:, 2], ctr[:, 1] + bp[:, 3]], axis=1))
            kpss.append(kp.reshape(-1, 5, 2) + ctr[:, None, :])
            scores.append(sc[keep])
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        boxes, scores, kpss = np.concatenate(boxes), np.concatenate(scores), np.concatenate(kpss)
        keep = _nms(boxes, scores, C.NMS_THRESH)
        return boxes[keep], scores[keep], kpss[keep]

    def embed(self, rgb: np.ndarray, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Align each face to the 112x112 ArcFace template. -> embeddings (n,512) L2-normalised, blur (n,)."""
        crops = [cv2.warpAffine(rgb, _umeyama(k.astype(np.float32), ARCFACE_DST), (112, 112), borderValue=0)
                 for k in kps]
        blur = np.array([cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() for c in crops],
                        np.float32)
        batch = (np.stack(crops).astype(np.float32) - 127.5) / 127.5
        batch = batch.transpose(0, 3, 1, 2)
        n = len(batch)
        if C.FLIP_TTA:
            batch = np.concatenate([batch, batch[..., ::-1]])
        out = self.rec.run(None, {self.rec_in: np.ascontiguousarray(batch)})[0].reshape(len(batch), -1)
        emb = out[:n] + out[n:] if C.FLIP_TTA else out
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        return emb.astype(np.float32), blur

    def analyze(self, rgb: np.ndarray) -> list[dict]:
        """All faces in an image with relative bbox/landmarks, quality measures and embedding."""
        boxes, scores, kps = self.detect(rgb)
        if len(boxes) == 0:
            return []
        px = np.sqrt(np.maximum(boxes[:, 2] - boxes[:, 0], 1) * np.maximum(boxes[:, 3] - boxes[:, 1], 1))
        keep = px >= C.MIN_FACE_STORE_PX
        if not keep.any():
            return []
        boxes, scores, kps, px = boxes[keep], scores[keep], kps[keep], px[keep]
        emb, blur = self.embed(rgb, kps)
        h, w = rgb.shape[:2]
        rel = np.array([w, h], np.float32)
        faces = []
        for i in range(len(boxes)):
            k = kps[i]
            eye_d = max(float(np.hypot(*(k[1] - k[0]))), 1e-3)
            yaw = float((k[2, 0] - (k[0, 0] + k[1, 0]) / 2) / eye_d)
            faces.append(dict(
                box=np.clip(boxes[i].reshape(2, 2) / rel, 0, 1).reshape(4),
                kps=(k / rel).astype(np.float32).reshape(10),
                det_score=float(scores[i]), face_px=float(px[i]), yaw=yaw, blur=float(blur[i]), emb=emb[i]))
        return faces
