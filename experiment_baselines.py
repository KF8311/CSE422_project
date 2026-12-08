"""Run temporal mean, temporal median, and classical L2-PCA baselines.

Usage: ``python experiment_baselines.py``. The input is the same pixel-by-frame
matrix produced by ``video_to_matrix.py``; each baseline writes a video and a
row in ``experiments/baselines_summary.csv``. Each method gets its own folder,
text log, and output video under ``experiments/``, matching the RPCA runner.
"""

import argparse
import csv
import logging
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from tqdm import tqdm


INPUT_PATH = Path("video_matrix.npy")
OUTPUT_DIR = Path("experiments")
WIDTH = 240
HEIGHT = 160
MAX_FRAMES = 200
FPS = 25
DEFAULT_PCA_RANK = 5


def temporal_mean(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the per-pixel temporal mean as a fixed background estimate."""
    background = np.mean(D, axis=1, keepdims=True)
    return np.broadcast_to(background, D.shape), np.abs(D - background)


def temporal_median(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the per-pixel temporal median as a fixed background estimate."""
    background = np.median(D, axis=1, keepdims=True)
    return np.broadcast_to(background, D.shape), np.abs(D - background)


def classical_l2_pca(D: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank-k PCA reconstruction with squared Frobenius (L2) error.

    Frames are columns and pixels are features. PCA is centered across frames;
    the temporal mean is added back to the rank-k reconstruction. The residual
    magnitude is the foreground score. This uses an exact SVD for a clear,
    classical baseline, so runtime grows quickly with video size.
    """
    if not 1 <= rank <= min(D.shape[0], D.shape[1]):
        raise ValueError(f"rank must be between 1 and {min(D.shape)}")
    mean = np.mean(D, axis=1, keepdims=True)
    centered = D - mean
    U, singular_values, Vt = np.linalg.svd(centered, full_matrices=False)
    background = mean + (U[:, :rank] * singular_values[:rank]) @ Vt[:rank, :]
    foreground = np.abs(D - background)
    return background, foreground


def save_video(D: np.ndarray, background: np.ndarray, foreground: np.ndarray,
               output_path: Path, name: str) -> None:
    if D.shape[0] != WIDTH * HEIGHT:
        raise ValueError(
            f"Input has {D.shape[0]} pixels per frame; expected WIDTH*HEIGHT="
            f"{WIDTH * HEIGHT}. Update WIDTH and HEIGHT."
        )
    if not FFMpegWriter.isAvailable():
        raise RuntimeError("FFmpeg is required to save baseline videos.")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    images = [
        axes[0].imshow(D[:, 0].reshape(HEIGHT, WIDTH), cmap="gray", vmin=0, vmax=1),
        axes[1].imshow(background[:, 0].reshape(HEIGHT, WIDTH), cmap="gray", vmin=0, vmax=1),
        axes[2].imshow(foreground[:, 0].reshape(HEIGHT, WIDTH), cmap="gray", vmin=0, vmax=1),
    ]
    for axis, title in zip(axes, ("Original", "Estimated Background", "Absolute Residual")):
        axis.set_title(title)
        axis.axis("off")
    title = fig.suptitle(f"{name}: frame 1/{D.shape[1]}")

    def update(index):
        images[0].set_data(D[:, index].reshape(HEIGHT, WIDTH))
        images[1].set_data(background[:, index].reshape(HEIGHT, WIDTH))
        images[2].set_data(foreground[:, index].reshape(HEIGHT, WIDTH))
        title.set_text(f"{name}: frame {index + 1}/{D.shape[1]}")
    fig.tight_layout()
    writer = FFMpegWriter(fps=FPS)
    with writer.saving(fig, str(output_path), dpi=fig.dpi):
        for index in tqdm(range(D.shape[1]), desc=f"Saving {name}", unit="frame"):
            update(index)
            writer.grab_frame()
    plt.close(fig)


def run_baseline(name: str, D: np.ndarray, rank: int) -> dict:
    experiment_dir = OUTPUT_DIR / name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"baseline_experiment.{name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (
        logging.FileHandler(experiment_dir / f"{name}.txt", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    kwargs = {"rank": rank} if name == "classical_l2_pca" else {}
    logger.info("Starting %s with kwargs=%s; input_shape=%s", name, kwargs, D.shape)
    start = time.perf_counter()
    tracemalloc.start()
    try:
        if name == "temporal_mean":
            background, foreground = temporal_mean(D)
        elif name == "temporal_median":
            background, foreground = temporal_median(D)
        else:
            background, foreground = classical_l2_pca(D, rank)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed = time.perf_counter() - start
    residual_ratio = float(np.linalg.norm(D - background) / max(np.linalg.norm(D), 1e-12))
    video_path = experiment_dir / f"{name}.mp4"
    save_video(D, background, foreground, video_path, name)
    logger.info(
        "Finished in %.3fs; peak_traced_memory_mb=%.2f; "
        "relative_residual_l2=%.6e; video=%s",
        elapsed, peak_bytes / (1024 ** 2), residual_ratio, video_path,
    )
    for handler in logger.handlers:
        handler.flush()
        handler.close()
    logger.handlers.clear()
    return {
        "method": name,
        "pca_rank": rank if name == "classical_l2_pca" else "",
        "seconds": elapsed,
        "peak_traced_memory_mb": peak_bytes / (1024 ** 2),
        "relative_residual_l2": residual_ratio,
        "video": str(video_path),
        "log": str(experiment_dir / f"{name}.txt"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_PATH, help="pixel-by-frame .npy matrix")
    parser.add_argument("--rank", type=int, default=DEFAULT_PCA_RANK,
                        help="number of principal components for classical PCA")
    parser.add_argument("--max-frames", type=int, default=MAX_FRAMES,
                        help="maximum frames to process; use 0 for all frames")
    parser.add_argument("methods", nargs="*",
                        choices=("temporal_mean", "temporal_median", "classical_l2_pca"),
                        help="methods to run (default: all three)")
    args = parser.parse_args()

    D = np.load(args.input).astype(np.float32) / 255.0
    if D.ndim != 2 or D.shape[0] == 0 or D.shape[1] == 0:
        raise ValueError("Input must be a non-empty pixel-by-frame matrix.")
    if args.max_frames > 0:
        D = D[:, :args.max_frames]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = args.methods or ["temporal_mean", "temporal_median", "classical_l2_pca"]
    rows = []
    for name in tqdm(selected, desc="Baselines", unit="method"):
        rows.append(run_baseline(name, D, args.rank))
    summary_path = OUTPUT_DIR / "baselines_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Baseline summary saved to {summary_path}")


if __name__ == "__main__":
    main()
