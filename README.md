# CSE422_project
As title

# Guide
## 1. Install depenencies
Install [Python](https://www.python.org/downloads/) from the offical site.

And then start a virtual environment:
Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Linux:
```bash
source .venv/bin/activate
uv pip install -r requirements.txt
```

## 2. Convert the video to matrix
```bash
python video_to_matrix.py
```

## 3. Run RPCA
```bash
python experiment_rpca.py test1
```
Substitute `test1` with the test you want to use.

## 4. Run classical baselines
```bash
python experiment_baselines.py
```
This runs temporal mean, temporal median, and centered rank-k classical
($L_2$) PCA on the same pixel-by-frame matrix. PCA defaults to rank 5; change
it with `--rank` (for example, `--rank 10`). Use `--max-frames 0` to process
all frames instead of the default first 200. You can run a subset by naming
methods, such as `python experiment_baselines.py temporal_mean classical_l2_pca`.
Like the RPCA runner, each method writes a text log and visualization video
inside its own folder under `experiments/`; the combined results go to
`experiments/baselines_summary.csv`. The script assumes the matrix was
generated at 240x160; update `WIDTH` and `HEIGHT` in the script for a different
resolution.
