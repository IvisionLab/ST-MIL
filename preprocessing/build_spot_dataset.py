#!/usr/bin/env python
"""
Build the spot table and the spot-aligned patches from KPMP Visium data.

For every slide, this script pairs each capture spot with the histology patch
centred on it and with the log1p(CP10K) expression of the 20 panel markers:

    <patches-dir>/<slide_id>/<slide_id>-<barcode>.png
    <out-csv>                                        one row per spot

Inputs are one 10x Visium ``.h5ad`` per slide (spot coordinates in
``obsm['spatial']``, raw counts in ``layers['counts']`` or ``X``) and the
matching whole-slide image. See docs/data.md for the resulting schema and for
how to obtain the source files from KPMP.

    python preprocessing/build_spot_dataset.py \
        --h5ad-dir data/st --wsi-dir data/wsi --patches-dir data/patches \
        --out-csv data/dataset_spot_patch_gene.csv

Note: this is the reference implementation of the preprocessing described in
Section IV-A of the paper. The published spot table was produced with this
procedure; regenerating it requires access to the KPMP source files.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from secondoe.config import ATN_GENES, FIBROSIS_GENES

PANELS = {"ATN": ATN_GENES, "Fibrosis": FIBROSIS_GENES}
PATCH_SIZES = (112, 224)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad-dir", type=Path, required=True)
    parser.add_argument("--wsi-dir", type=Path, required=True)
    parser.add_argument("--patches-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--wsi-suffix", default=".tif")
    parser.add_argument(
        "--patch-size",
        default="auto",
        help="patch side in pixels, or 'auto' to derive it from the spot pitch",
    )
    parser.add_argument(
        "--skip-patches",
        action="store_true",
        help="only write the spot table (patches already extracted)",
    )
    return parser.parse_args()


def counts_matrix(adata) -> tuple:
    """Raw counts of the slide, plus a label saying where they came from."""
    if "counts" in adata.layers:
        return adata.layers["counts"], "layers['counts']"
    return adata.X, "X"


def to_dense(matrix, columns: Optional[List[int]] = None) -> np.ndarray:
    if columns is not None:
        matrix = matrix[:, columns]
    return np.asarray(matrix.todense()) if hasattr(matrix, "todense") else np.asarray(matrix)


def choose_patch_size(coords: np.ndarray) -> int:
    """
    Largest supported patch that tiles the spot grid without overlap.

    The spot pitch is estimated as the median nearest-neighbour distance
    between capture spots, in level-0 pixels.
    """
    from scipy.spatial import cKDTree

    distances, _ = cKDTree(coords).query(coords, k=2)
    pitch = float(np.median(distances[:, 1]))
    for size in sorted(PATCH_SIZES, reverse=True):
        if pitch >= size:
            return size
    return min(PATCH_SIZES)


def module_scores(adata, panel: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
    """Scanpy ``score_genes`` for each panel, on normalised log1p data."""
    import scanpy as sc

    scored = adata.copy()
    sc.pp.normalize_total(scored, target_sum=1e4)
    sc.pp.log1p(scored)

    scores = {}
    for name, genes in panel.items():
        present = [g for g in genes if g in scored.var_names]
        sc.tl.score_genes(scored, present, score_name=f"{name}_like_score_scanpy")
        scores[f"{name}_like_score_scanpy"] = np.asarray(
            scored.obs[f"{name}_like_score_scanpy"]
        )
    return scores


def extract_patch(slide, x: int, y: int, size: int):
    """Crop a level-0 patch centred on a spot."""
    half = size // 2
    return slide.read_region((int(x) - half, int(y) - half), 0, (size, size)).convert(
        "RGB"
    )


def process_slide(
    h5ad_path: Path,
    wsi_path: Path,
    patches_dir: Path,
    patch_size,
    skip_patches: bool,
) -> pd.DataFrame:
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path)
    slide_id = h5ad_path.stem

    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    size = choose_patch_size(coords) if patch_size == "auto" else int(patch_size)

    counts, counts_source = counts_matrix(adata)
    total_counts = np.asarray(to_dense(counts).sum(axis=1)).ravel()
    n_genes = np.asarray((to_dense(counts) > 0).sum(axis=1)).ravel()

    # CP10K normalisation followed by log1p, restricted to the marker panel.
    scale = np.divide(
        1e4, total_counts, out=np.zeros_like(total_counts), where=total_counts > 0
    )

    rows: Dict[str, np.ndarray] = {}
    for panel_name, genes in PANELS.items():
        present = [g for g in genes if g in adata.var_names]
        missing = sorted(set(genes) - set(present))
        if missing:
            print(f"    Warning: {slide_id} is missing {missing}")

        indices = [adata.var_names.get_loc(g) for g in present]
        panel_counts = to_dense(counts, indices)
        panel_log = np.log1p(panel_counts * scale[:, None])

        for i, gene in enumerate(present):
            rows[f"{panel_name}_{gene}_count"] = panel_counts[:, i]
            rows[f"{panel_name}_{gene}_log1pCP10K"] = panel_log[:, i]
        for gene in missing:
            rows[f"{panel_name}_{gene}_count"] = np.zeros(adata.n_obs)
            rows[f"{panel_name}_{gene}_log1pCP10K"] = np.zeros(adata.n_obs)

        detected = (panel_counts > 0).sum(axis=1)
        rows[f"{panel_name}_n_detected"] = detected
        rows[f"{panel_name}_all_zero"] = detected == 0

    scores = module_scores(adata, PANELS)

    barcodes = list(adata.obs_names)
    spot_ids = [f"{slide_id}-{barcode}" for barcode in barcodes]
    in_tissue = (
        np.asarray(adata.obs["in_tissue"]).astype(bool)
        if "in_tissue" in adata.obs
        else np.ones(adata.n_obs, dtype=bool)
    )

    slide_patches_dir = Path(patches_dir) / slide_id
    if not skip_patches:
        import openslide

        slide_patches_dir.mkdir(parents=True, exist_ok=True)
        slide = openslide.OpenSlide(str(wsi_path))
        for spot_id, (x, y) in zip(spot_ids, coords):
            extract_patch(slide, x, y, size).save(
                slide_patches_dir / f"{spot_id}.png"
            )
        slide.close()

    table = {
        "h5ad_file": h5ad_path.name,
        "spot_id": spot_ids,
        "patch_path": [str(slide_patches_dir / f"{s}.png") for s in spot_ids],
        "size_patch": size,
        "X": coords[:, 0],
        "Y": coords[:, 1],
        "analysis_status": np.where(in_tissue, "analyzed", "not_analyzed"),
        "counts_source": counts_source,
        "total_counts": total_counts,
        "n_genes_by_counts": n_genes,
    }
    table.update(rows)
    table.update(scores)

    return pd.DataFrame(table)


def main() -> None:
    args = parse_args()

    h5ad_files = sorted(Path(args.h5ad_dir).glob("*.h5ad"))
    if not h5ad_files:
        raise SystemExit(f"No .h5ad files found in {args.h5ad_dir}")

    frames = []
    for h5ad_path in h5ad_files:
        wsi_path = Path(args.wsi_dir) / f"{h5ad_path.stem}{args.wsi_suffix}"
        if not wsi_path.exists() and not args.skip_patches:
            print(f"  {h5ad_path.stem}: WSI not found ({wsi_path}), skipping")
            continue

        print(f"  {h5ad_path.stem} ...")
        frames.append(
            process_slide(
                h5ad_path,
                wsi_path,
                args.patches_dir,
                args.patch_size,
                args.skip_patches,
            )
        )

    if not frames:
        raise SystemExit("No slide could be processed.")

    table = pd.concat(frames, ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    print(
        f"\nWrote {len(table)} spots from {len(frames)} slides -> {args.out_csv}"
    )


if __name__ == "__main__":
    main()
