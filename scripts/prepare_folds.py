#!/usr/bin/env python
"""
Build the LOOCV folds and the fold-specific marker scalers.

Run once before training. Every fold holds out one slide for testing and a
stratified 10% of the remaining slides for early stopping; marker statistics
are estimated on training slides only.

    python scripts/prepare_folds.py
"""
from __future__ import annotations

import argparse

from secondoe.config import MIN_GENES_DETECTED, MIN_TOTAL_COUNTS
from secondoe.data import (
    compute_and_save_scaler,
    filter_slides_with_labels,
    gene_columns,
    generate_loocv_folds,
    load_slide_labels,
    load_spot_table,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-counts",
        type=int,
        default=MIN_TOTAL_COUNTS,
        help="minimum total UMI counts to keep a spot (default: %(default)s)",
    )
    parser.add_argument(
        "--min-genes",
        type=int,
        default=MIN_GENES_DETECTED,
        help="minimum genes detected to keep a spot (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    slide_labels = load_slide_labels()
    n_aki = sum(1 for label in slide_labels.values() if label == 0)
    n_ckd = len(slide_labels) - n_aki
    print(f"Cohort: {n_aki} AKI, {n_ckd} CKD, {len(slide_labels)} slides")

    spot_df = load_spot_table(
        min_total_counts=args.min_counts, min_genes_detected=args.min_genes
    )
    spot_df = filter_slides_with_labels(spot_df, slide_labels)

    spots_per_slide = spot_df.groupby("slide_id").size()
    print(
        f"Spots per slide - min {spots_per_slide.min()}, "
        f"median {spots_per_slide.median():.0f}, max {spots_per_slide.max()}"
    )

    folds = generate_loocv_folds(slide_labels)

    cols = gene_columns()
    for fold in folds:
        compute_and_save_scaler(spot_df, fold.train_slides, fold.fold_idx, cols)

    print(f"Done: {len(folds)} folds and scalers written.")


if __name__ == "__main__":
    main()
