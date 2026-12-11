# CSE422 Project

## Setup

Install Python, then create and activate a virtual environment from the project folder.

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install [FFmpeg](https://ffmpeg.org/download.html) and make sure `ffmpeg` is on your PATH to save output videos.

## Run

The video converter reads the PETS09 frames from `dataset/PETS09-S2L1/img1/` and writes `video_matrix.npy`:

```bash
python video_to_matrix.py
```

Run one RPCA parameter experiment (replace `test1` with `test2` through `test20`, or omit it to run all experiments):

```bash
python experiment_rpca.py test1
```

Run the temporal mean, temporal median, and classical PCA baselines:

```bash
python experiment_baselines.py
```

Both runners read `video_matrix.npy` and save logs and videos under `experiments/`.
