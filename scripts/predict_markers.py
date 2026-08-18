#!/usr/bin/env python
"""
Produce the second-order embeddings used as MIL instance features.

For every fold, that fold's regressor is applied to all patches of all slides
and the predicted 20-d marker vectors are written to one HDF5 file per fold:

    outputs/gene_vectors/fold_XXXX.h5
        <slide_id>/gene_vectors  (N_spots, 20)
        <slide_id>/spot_ids      (N_spots,)

    python scripts/predict_markers.py --all-folds
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from secondoe.config import GENE_VECTORS_DIR, REGRESSION_CKPT_DIR
from secondoe.data import count_folds, load_fold
from secondoe.regression import load_regressor, write_fold_vectors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int)
    group.add_argument("--all-folds", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out-dir", type=Path, default=GENE_VECTORS_DIR)
    parser.add_argument(
        "--overwrite", action="store_true", help="recompute folds already on disk"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    n_folds = count_folds()
    slide_ids = sorted(load_fold(0).label_map)
    fold_indices = range(n_folds) if args.all_folds else [args.fold]

    for fold_idx in fold_indices:
        out_path = args.out_dir / f"fold_{fold_idx:04d}.h5"
        if out_path.exists() and not args.overwrite:
            print(f"Fold {fold_idx:04d}: already present, skipping.")
            continue

        print(f"Predicting fold {fold_idx:04d} / {n_folds} ...")
        model = load_regressor(
            REGRESSION_CKPT_DIR / f"fold_{fold_idx:04d}_best.pt", args.device
        )
        write_fold_vectors(
            model, slide_ids, out_path, fold_idx, device=args.device
        )
        print(f"  -> {out_path} ({len(slide_ids)} slides)")


if __name__ == "__main__":
    main()
