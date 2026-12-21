# Face Finder

Finds all photos of one person in your photo folders. **Everything runs on your own computer** - no photo,
face or result is ever uploaded. Your originals are only read, never changed or moved.

## For everyone: the Windows app

1. Open the **Releases** page of this repository (right side) and download **`FaceFinder.exe`**.
2. Double-click it. Windows may show *"Windows protected your PC"* because the app is not code-signed:
   click **More info**, then **Run anyway**.
3. **Add folder...** - choose the folder(s) with your photos (sub-folders are included).
4. **Browse...** - choose where the results should be saved (not inside a photo folder, e.g. your Desktop).
5. Press **Start**. The first time, the app downloads the face recognition models once (about 290 MB);
   after that it works fully offline. Scanning runs in the background and can be paused - closing the app is
   fine too, the next **Start** continues where it stopped.
6. When the scan is done, a window shows the people found. **Click the card(s) of the person you are looking for**
   and press *Copy the photos*.
7. Open the results folder and **sort by Name, descending**: the number in front of each file name is the match
   (1.000 = certain), the best come first. Stop looking where it gets bad. `matches.csv` lists every photo with its
   score and where the original is.

No graphics card is needed (the app runs on the processor only). Speed depends on the PC: about 6 photos per second
on a fast desktop (1,000 photos in under 3 minutes), several times slower on an old laptop - leave it plugged in and
let it run, pause whenever you like. On a weak PC pick the scan speed **Fast** (preselected for PCs with 4 or fewer
cores): about twice as fast, and it only misses very small faces. The app runs at low priority so the PC stays usable.

Not covered: videos (only still images: JPG, PNG, HEIC, WebP, TIFF, BMP and camera RAW files). No tool is perfect -
look at the top of the list first; the lower the number, the more wrong photos you will see.

The app keeps its models and last settings in `%LOCALAPPDATA%\FaceFinder`; a log of each run is in the
`FaceFinder data` folder inside your results folder (delete the folder to start over).

## How it works

Faces are found with SCRFD and turned into 512-number fingerprints with ArcFace (the InsightFace `buffalo_l`
models, run through ONNX Runtime). Similar fingerprints are grouped into people; you pick the person; every photo is
then scored by how close its faces are to that person's faces. This repository contains no model files: the app
downloads them from the official InsightFace release (https://github.com/deepinsight/insightface/releases/tag/v0.7).
Note that those pretrained models are published for non-commercial research use.

## For developers: the scripts

Run from source with `.venv\Scripts\python.exe <script>` (NVIDIA GPU via `requirements.txt`; falls back to CPU).
Personal settings go into a git-ignored `config_local.py` (any name from `config.py` can be overridden there:
`PHOTO_ROOTS`, `OUT_ROOT`, `CLUSTER_IDS`, ...).

| Step | Script | What it does |
|---|---|---|
| 0 | `download_models.py` | once: fetch the 2 model files into `models\` |
| 1 | `scan.py` | detect faces + embeddings -> `data\faces_<run>.db`. **Resumable**: Ctrl+C or create file `STOP` to pause, run again to continue |
| 2 | `cluster.py` | group faces into persons, write contact sheets to `<OUT_ROOT>\<run>\clusters` |
| 3 | `export.py` | score every photo against the chosen cluster ids (`CLUSTER_IDS`) and/or sample photos in `reference\dad\`, export to `<OUT_ROOT>\<run>\<PERSON_NAME>` as `0.834_IMG_1234.jpg` + `matches.csv` |
| - | `app.py` | the Windows GUI (uses `pipeline.py`, which drives the scripts above) |

Camera RAW is decoded with rawpy; files with the same name and exact size are scanned once (a RAW next to its same-name
JPG too), the skipped copies are listed in the `also_at` column of `matches.csv`. Try `TEST_MODE = True` first
(3000 random photos, separate DB).

Build the exe (CPU build, one file): `powershell -ExecutionPolicy Bypass -File build_exe.ps1` -> `dist\FaceFinder.exe`.
Headless check of a build: set `FACEFINDER_SELFTEST` to a settings JSON (`photo_dirs`, `out_dir`) and run the exe;
the result is written to `selftest.txt` in the results folder.
