#!/usr/bin/env python
"""
Train the gene regressor under LOOCV (patch features -> 20 marker z-scores).

For every fold: build the spot datasets, train the MLP with early stopping on
validation Pearson correlation, and evaluate per-gene correlation on the
held-out slide.

    python scripts/train_regressor.py                # all folds
    python scripts/train_regressor.py --folds 0 1 2  # selected folds
"""
from __future__ import annotations

import argparse
import json
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from secondoe.config import ALL_GENES, REGRESSION_BATCH, RESULTS_DIR
from secondoe.data import (
    apply_scaler,
    count_folds,
    filter_slides_with_labels,
    load_fold,
    load_scaler,
    load_slide_labels,
    load_spot_table,
)
from secondoe.regression import (
    SpotRegressionDataset,
    evaluate_fold,
    print_evaluation,
    train_fold,
)
from secondoe.seed import set_seed

OUT_DIR = RESULTS_DIR / "regression"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _loader(dataset, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=REGRESSION_BATCH,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {args.device}")

    slide_labels = load_slide_labels()
    spot_df = filter_slides_with_labels(load_spot_table(), slide_labels)

    n_folds = count_folds()
    fold_indices = args.folds if args.folds is not None else list(range(n_folds))
    all_results: Dict[str, dict] = {}

    for fold_idx in fold_indices:
        print(f"\n{'=' * 60}\nFold {fold_idx:04d} / {n_folds - 1}")

        fold = load_fold(fold_idx)
        # Standardise once per fold with training-slide statistics only.
        scaled_df = apply_scaler(spot_df, load_scaler(fold_idx))

        train_ds = SpotRegressionDataset(fold.train_slides, scaled_df)
        val_ds = SpotRegressionDataset(fold.val_slides, scaled_df)
        test_ds = SpotRegressionDataset([fold.test_slide], scaled_df)
        print(
            f"  train={len(train_ds)} | val={len(val_ds)} | "
            f"test={len(test_ds)} spots"
        )

        model = train_fold(
            fold_idx,
            _loader(train_ds, args.num_workers, shuffle=True),
            _loader(val_ds, args.num_workers, shuffle=False),
            device=args.device,
            base_seed=args.seed,
        )
        results = evaluate_fold(
            model, _loader(test_ds, args.num_workers, shuffle=False), args.device
        )
        print_evaluation(results, fold_idx)

        all_results[fold.test_slide] = results
        (OUT_DIR / f"fold_{fold_idx:04d}_{fold.test_slide}.json").write_text(
            json.dumps(results, indent=2)
        )

    if len(all_results) > 1:
        _save_summary(all_results)


def _save_summary(all_results: Dict[str, dict]) -> None:
    summary: dict = {"per_slide": all_results, "aggregate": {}}

    for gene in ALL_GENES + ["mean", "median"]:
        values = [r[gene] for r in all_results.values() if gene in r]
        summary["aggregate"][gene] = {
            "mean": float(np.nanmean(values)),
            "median": float(np.nanmedian(values)),
            "std": float(np.nanstd(values)),
        }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'=' * 60}\nLOOCV summary - mean Pearson per gene:")
    for gene in ALL_GENES:
        agg = summary["aggregate"][gene]
        print(
            f"  {gene:<12} {agg['mean']:+.3f} +/- {agg['std']:.3f}  "
            + "#" * int(max(0.0, agg["mean"]) * 20)
        )
    print(f"\n  Overall mean Pearson: {summary['aggregate']['mean']['mean']:+.3f}")
    print(f"  Results -> {OUT_DIR}")


if __name__ == "__main__":
    main()
