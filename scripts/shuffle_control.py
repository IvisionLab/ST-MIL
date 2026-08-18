#!/usr/bin/env python
"""
Shuffled-target control: does the gain come from biology or from compression?

The pipeline is rerun unchanged except for one thing: inside each fold, the
marker targets are permuted across training spots before the regressor is
trained. This preserves the target marginals and the 20-d bottleneck while
destroying the image-expression correspondence. Validation targets are left
intact and the test slide is never touched.

If the gain came from dimensionality reduction alone, this control would score
like the real pipeline; in the paper it collapses to chance (AUROC 0.470).

    python scripts/shuffle_control.py --all-folds
"""
from __future__ import annotations

import argparse
import json
from typing import List

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from secondoe.config import (
    CHECKPOINT_DIR,
    EXPERIMENT_SEEDS,
    FEATURES_DIR,
    OUTPUT_DIR,
    REGRESSION_BATCH,
    RESULTS_DIR,
)
from secondoe.data import (
    apply_scaler,
    count_folds,
    filter_slides_with_labels,
    load_fold,
    load_scaler,
    load_slide_labels,
    load_spot_table,
)
from secondoe.mil import (
    WSIGeneDataset,
    collate_bags,
    evaluate_clam_fold,
    train_clam_fold,
)
from secondoe.regression import SpotRegressionDataset, train_fold, write_fold_vectors
from secondoe.seed import set_seed

SHUFFLED_VECTORS_DIR = OUTPUT_DIR / "gene_vectors_shuffled"
OUT_DIR = RESULTS_DIR / "shuffle_control"


class ShuffledSpotDataset(SpotRegressionDataset):
    """Spot dataset whose marker targets are permuted across all spots."""

    def __init__(self, slide_ids, scaled_spot_df, shuffle_seed: int, **kwargs):
        super().__init__(slide_ids, scaled_spot_df, **kwargs)
        permutation = np.random.default_rng(shuffle_seed).permutation(
            len(self._targets)
        )
        self._targets = [self._targets[i] for i in permutation]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int)
    group.add_argument("--all-folds", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=EXPERIMENT_SEEDS)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def _spot_loader(dataset, num_workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=REGRESSION_BATCH,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def _bag_loader(dataset, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset, batch_size=1, shuffle=shuffle, collate_fn=collate_bags
    )


def run_seed(
    seed: int,
    fold_indices: List[int],
    spot_df,
    slide_labels: dict,
    slide_ids: List[str],
    device: str,
    num_workers: int,
) -> List[dict]:
    set_seed(seed)
    vectors_dir = SHUFFLED_VECTORS_DIR / f"seed_{seed}"
    regressor_ckpt_dir = CHECKPOINT_DIR / "shuffle_control" / f"seed_{seed}" / "regression"
    mil_ckpt_dir = CHECKPOINT_DIR / "shuffle_control" / f"seed_{seed}" / "clam_mb"

    fold_results = []
    for fold_idx in fold_indices:
        fold = load_fold(fold_idx)
        scaled_df = apply_scaler(spot_df, load_scaler(fold_idx))
        print(f"  Fold {fold_idx:04d} ...", flush=True)

        # 1. Regressor trained on permuted targets (validation left intact).
        train_ds = ShuffledSpotDataset(
            fold.train_slides, scaled_df, shuffle_seed=seed + fold_idx
        )
        val_ds = SpotRegressionDataset(fold.val_slides, scaled_df)
        regressor = train_fold(
            fold_idx,
            _spot_loader(train_ds, num_workers, shuffle=True),
            _spot_loader(val_ds, num_workers, shuffle=False),
            device=device,
            ckpt_dir=regressor_ckpt_dir,
            base_seed=seed,
        )

        # 2. Marker prediction over all patches, exactly as in the real pipeline.
        write_fold_vectors(
            regressor,
            slide_ids,
            vectors_dir / f"fold_{fold_idx:04d}.h5",
            fold_idx,
            device=device,
            features_dir=FEATURES_DIR,
            attrs={"shuffled": True},
        )

        # 3. CLAM-MB on the shuffled instance space.
        def bags(ids):
            return WSIGeneDataset(ids, slide_labels, fold_idx, vectors_dir)

        model = train_clam_fold(
            fold_idx,
            "mb",
            "genes",
            _bag_loader(bags(fold.train_slides), True),
            _bag_loader(bags(fold.val_slides), False),
            ckpt_dir=mil_ckpt_dir,
            device=device,
            base_seed=seed,
        )
        result = evaluate_clam_fold(
            model, _bag_loader(bags([fold.test_slide]), False), device=device
        )
        fold_results.append(result)
        print(
            f"    {result['wsi_ids'][0]}: label={result['labels'][0]} "
            f"pred={result['preds'][0]} P(CKD)={result['probs'][0]:.3f}"
        )

    return fold_results


def main() -> None:
    args = parse_args()

    slide_labels = load_slide_labels()
    spot_df = filter_slides_with_labels(load_spot_table(), slide_labels)

    n_folds = count_folds()
    fold_indices = list(range(n_folds)) if args.all_folds else [args.fold]
    slide_ids = sorted(load_fold(0).label_map)

    all_results = {}
    for seed in args.seeds:
        print(f"\n{'=' * 60}\nShuffled-target control - seed {seed}\n{'=' * 60}")
        fold_results = run_seed(
            seed,
            fold_indices,
            spot_df,
            slide_labels,
            slide_ids,
            args.device,
            args.num_workers,
        )

        if not args.all_folds:
            continue

        labels = [r["labels"][0] for r in fold_results]
        preds = [r["preds"][0] for r in fold_results]
        probs = [r["probs"][0] for r in fold_results]
        all_results[seed] = {
            "auroc": roc_auc_score(labels, probs),
            "f1_macro": f1_score(labels, preds, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(labels, preds),
            "per_fold": [
                {
                    "wsi_id": r["wsi_ids"][0],
                    "label": r["labels"][0],
                    "pred": r["preds"][0],
                    "prob": r["probs"][0],
                }
                for r in fold_results
            ],
        }
        print(
            f"\n  Seed {seed}: AUROC={all_results[seed]['auroc']:.3f} "
            f"macro-F1={all_results[seed]['f1_macro']:.3f}"
        )

    if not all_results:
        return

    aurocs = [v["auroc"] for v in all_results.values()]
    f1s = [v["f1_macro"] for v in all_results.values()]
    print(f"\n{'=' * 60}")
    print(f"Shuffled-target control over {len(aurocs)} seeds")
    print(f"  AUROC:    {np.mean(aurocs):.3f} +/- {np.std(aurocs):.3f}")
    print(f"  Macro-F1: {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "results_shuffle_control.json"
    out_path.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
