#!/usr/bin/env python
"""
Qualitative maps: measured module score vs. MIL attention on the same slide.

Produces the four panels of Fig. 3, each as a PDF and a PNG of identical
physical size so they can be placed side by side in LaTeX:

    ATN-LIKE       measured ATN-like score on an AKI slide
    AKI-CLAM       CLAM-MB attention on the same slide
    FIBROSIS-LIKE  measured fibrosis-like score on a CKD slide
    CKD-CLAM       CLAM-MB attention on the same slide

All maps are min-max normalised to [0, 1].

    python scripts/make_figures.py --aki-slide 27-10052 --ckd-slide 34-11066

Requires the whole-slide images (SECONDOE_WSI_DIR) and openslide-python.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from secondoe.config import (
    CHECKPOINT_DIR,
    FOLDS_DIR,
    GENE_VECTORS_DIR,
    NUM_GENES,
    RESULTS_DIR,
    SPOT_TABLE_PATH,
    WSI_DIR,
)
from secondoe.mil import build_clam

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.pad_inches": 0.02,
    }
)

FIG_WIDTH, FIG_HEIGHT, AXES_RIGHT = 2.6, 3.4, 0.88


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aki-slide", required=True)
    parser.add_argument("--ckd-slide", required=True)
    parser.add_argument("--fold-aki", type=int, default=None)
    parser.add_argument("--fold-ckd", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="CLAM-MB checkpoints (default: outputs/checkpoints/mil/seed_<seed>/clam_mb_genes)",
    )
    parser.add_argument("--wsi-dir", type=Path, default=WSI_DIR)
    parser.add_argument("--wsi-suffix", default=".tif")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--alpha", type=float, default=0.62)
    parser.add_argument("--thumb-size", type=int, default=1500)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figs")
    return parser.parse_args()


def find_fold(slide_id: str) -> int:
    """The fold in which this slide is the held-out test slide."""
    for path in sorted(FOLDS_DIR.glob("fold_*.json")):
        fold = json.loads(path.read_text())
        if fold["test_slide"] == slide_id:
            return fold["fold_idx"]
    raise ValueError(f"Slide '{slide_id}' is not the test slide of any fold.")


def load_thumbnail(
    slide_id: str, wsi_dir: Path, suffix: str, target: int
) -> Tuple[np.ndarray, float]:
    import openslide

    slide = openslide.OpenSlide(str(Path(wsi_dir) / f"{slide_id}{suffix}"))
    width, height = slide.dimensions
    scale = target / max(width, height)
    thumbnail = slide.get_thumbnail((int(width * scale), int(height * scale)))
    slide.close()
    return np.array(thumbnail)[..., :3], scale


def load_spot_scores(slide_id: str, column: str) -> pd.DataFrame:
    df = pd.read_csv(SPOT_TABLE_PATH, usecols=["spot_id", "X", "Y", column])
    df = df[df["spot_id"].str.startswith(slide_id)].copy()
    return df.rename(columns={column: "value"}).reset_index(drop=True)


def load_attention(
    slide_id: str, fold_idx: int, ckpt_dir: Path, seed: int
) -> pd.DataFrame:
    """Attention of the trained CLAM-MB over the slide's second-order embeddings."""
    torch.manual_seed(seed)
    model = build_clam("mb", "genes", embed_dim=NUM_GENES)
    model.load_state_dict(
        torch.load(ckpt_dir / f"fold_{fold_idx:04d}_best.pt", map_location="cpu")
    )
    model.eval()

    with h5py.File(GENE_VECTORS_DIR / f"fold_{fold_idx:04d}.h5", "r") as f:
        bag = torch.tensor(f[slide_id]["gene_vectors"][:], dtype=torch.float32)
        spot_ids = [s.decode("utf-8") for s in f[slide_id]["spot_ids"][:]]

    with torch.inference_mode():
        _, _, _, attention, _ = model(bag, instance_eval=False)
    weights = attention.max(dim=0).values.cpu().numpy()   # max over class branches

    coords = pd.read_csv(SPOT_TABLE_PATH, usecols=["spot_id", "X", "Y"])
    return pd.DataFrame({"spot_id": spot_ids, "value": weights}).merge(
        coords, on="spot_id", how="left"
    )


def build_grid(
    df: pd.DataFrame,
    shape: tuple,
    scale: float,
    sigma: float,
    patch_size: int = 224,
) -> np.ndarray:
    """Paint one value per spot onto the thumbnail grid and smooth it."""
    height, width = shape[:2]
    grid = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float64)
    radius = max(1, int(patch_size * scale / 2))

    for _, row in df.iterrows():
        if pd.isna(row["value"]):
            continue
        cx, cy = int(row["X"] * scale), int(row["Y"] * scale)
        y0, y1 = max(0, cy - radius), min(height, cy + radius)
        x0, x1 = max(0, cx - radius), min(width, cx + radius)
        grid[y0:y1, x0:x1] += row["value"]
        counts[y0:y1, x0:x1] += 1

    covered = counts > 0
    grid[covered] /= counts[covered]

    smoothed = gaussian_filter(np.where(covered, grid, 0.0), sigma=sigma)
    mask = gaussian_filter(covered.astype(float), sigma=sigma)
    with np.errstate(invalid="ignore"):
        return np.where(mask > 0.01, smoothed / mask, np.nan)


def minmax(array: np.ndarray) -> np.ndarray:
    low, high = np.nanmin(array), np.nanmax(array)
    return np.zeros_like(array) if high == low else (array - low) / (high - low)


def tissue_limits(grid: np.ndarray, pad: int = 50) -> Tuple[tuple, tuple]:
    """
    Identical framing for both panels of a slide.

    The crop is expanded to the aspect ratio of the drawing area so every
    exported PDF has the same physical dimensions in LaTeX.
    """
    target_aspect = FIG_HEIGHT / (FIG_WIDTH * AXES_RIGHT)

    valid = ~np.isnan(grid)
    if not valid.any():
        return (0, grid.shape[1]), (grid.shape[0], 0)

    rows, cols = np.where(valid.any(axis=1))[0], np.where(valid.any(axis=0))[0]
    rmin, rmax = rows[[0, -1]]
    cmin, cmax = cols[[0, -1]]

    cy, cx = (rmin + rmax) / 2, (cmin + cmax) / 2
    height = (rmax - rmin) + 2 * pad
    width = (cmax - cmin) + 2 * pad

    if height / width < target_aspect:
        height = width * target_aspect
    else:
        width = height / target_aspect

    # Image rows run top to bottom, so ylim is (bottom, top).
    return (cx - width / 2, cx + width / 2), (cy + height / 2, cy - height / 2)


def save_panel(
    thumbnail: np.ndarray,
    grid: np.ndarray,
    cmap: str,
    alpha: float,
    out_path: Path,
    xlim: tuple,
    ylim: tuple,
) -> None:
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    ax.imshow(thumbnail, interpolation="bilinear")
    image = ax.imshow(
        np.ma.masked_invalid(grid),
        cmap=cmap,
        alpha=alpha,
        interpolation="bilinear",
        vmin=0,
        vmax=1,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.axis("off")

    bar = fig.colorbar(image, ax=ax, fraction=0.030, pad=0.015, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0", "0.5", "1"], fontsize=6)
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(width=0.4, length=2)

    fig.subplots_adjust(left=0, right=AXES_RIGHT, top=1, bottom=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # bbox_inches=None keeps every panel at exactly the same physical size.
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches=None)
    fig.savefig(out_path.with_suffix(".png"), format="png", bbox_inches=None)
    plt.close(fig)
    print(f"  saved -> {out_path.with_suffix('.pdf')}")


def main() -> None:
    args = parse_args()
    ckpt_dir = args.ckpt_dir or (
        CHECKPOINT_DIR / "mil" / f"seed_{args.seed}" / "clam_mb_genes"
    )

    fold_aki = args.fold_aki if args.fold_aki is not None else find_fold(args.aki_slide)
    fold_ckd = args.fold_ckd if args.fold_ckd is not None else find_fold(args.ckd_slide)
    print(f"AKI slide {args.aki_slide} (fold {fold_aki})")
    print(f"CKD slide {args.ckd_slide} (fold {fold_ckd})")

    panels = [
        (args.aki_slide, fold_aki, "ATN_like_score_scanpy", "RdPu",
         "ATN-LIKE", "AKI-CLAM"),
        (args.ckd_slide, fold_ckd, "Fibrosis_like_score_scanpy", "YlGn",
         "FIBROSIS-LIKE", "CKD-CLAM"),
    ]

    for slide_id, fold_idx, score_column, cmap, score_name, attn_name in panels:
        thumbnail, scale = load_thumbnail(
            slide_id, args.wsi_dir, args.wsi_suffix, args.thumb_size
        )
        score_grid = minmax(
            build_grid(
                load_spot_scores(slide_id, score_column),
                thumbnail.shape,
                scale,
                args.sigma,
            )
        )
        attention_grid = minmax(
            build_grid(
                load_attention(slide_id, fold_idx, ckpt_dir, args.seed),
                thumbnail.shape,
                scale,
                args.sigma,
            )
        )

        xlim, ylim = tissue_limits(score_grid)
        save_panel(thumbnail, score_grid, cmap, args.alpha,
                   args.out_dir / score_name, xlim, ylim)
        save_panel(thumbnail, attention_grid, cmap, args.alpha,
                   args.out_dir / attn_name, xlim, ylim)

    print(f"\nFigures written to {args.out_dir}")


if __name__ == "__main__":
    main()
