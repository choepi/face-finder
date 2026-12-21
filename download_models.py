"""One-time download of the two ONNX model files (SCRFD detector + ArcFace recognizer).
Source: official InsightFace release 'buffalo_l' (~280 MB zip, only 2 files are kept).
This is the ONLY script that touches the network. No photos or data are sent - it is a plain GET download."""
import hashlib
import urllib.request
import zipfile

import config as C

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
NEEDED = ["det_10g.onnx", "w600k_r50.onnx"]


def main() -> None:
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if all((C.MODEL_DIR / n).exists() for n in NEEDED):
        print("Models already present.")
        return
    zip_path = C.MODEL_DIR / "buffalo_l.zip"
    req = urllib.request.Request(URL, headers={"User-Agent": "face-finder-model-download"})
    with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        got, last = 0, 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            got += len(chunk)
            if got - last >= 25 << 20:
                last = got
                print(f"  {got / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    with zipfile.ZipFile(zip_path) as z:
        for n in NEEDED:
            z.extract(n, C.MODEL_DIR)
    zip_path.unlink()
    for n in NEEDED:
        p = C.MODEL_DIR / n
        print(f"{n}: {p.stat().st_size / 1e6:.1f} MB  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}...")


if __name__ == "__main__":
    main()
