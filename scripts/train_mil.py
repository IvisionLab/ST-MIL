#!/usr/bin/env python
"""
Slide-level AKI vs. CKD classification under LOOCV.

Two instance spaces are compared with identical aggregators:

    <arch>_genes    20-d second-order embeddings   (proposed)
    <arch>_visual   1024-d UNI embeddings          (morphology-only baseline)

with <arch> in {abmil, clam_sb, clam_mb}.

    python scripts/train_mil.py --all-folds --mode clam_mb_genes --seed 123
    python scripts/train_mil.py --fold 0 --mode abmil_visual
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from secondoe.config import CHECKPOINT_DIR, RESULTS_DIR
from secondoe.data import count_folds, load_fold, load_slide_labels
from secondoe.mil import (
    aggregate_loocv_results,
    build_mil_datasets,
    collate_bags,
    evaluate_abmil_fold,
    evaluate_clam_fold,
    print_mil_summary,
    train_abmil_fold,
    train_clam_fold,
)
from secondoe.seed import set_seed

ARCHITECTURES = ["abmil", "clam_sb", "clam_mb"]
INPUT_MODES = ["genes", "visual"]
VALID_MODES = [f"{arch}_{mode}" for arch in ARCHITECTURES for mode in INPUT_MODES]

MIL_BATCH_SIZE = 1   # one slide bag per gradient step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int)
    group.add_argument("--all-folds", action="store_true")
    parser.add_argument("--mode", choices=VALID_MODES, default="clam_mb_genes")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split_mode(mode: str) -> tuple[str, str]:
    """'clam_mb_genes' -> ('clam_mb', 'genes')."""
    arch, _, input_mode = mode.rpartition("_")
    return arch, input_mode


def make_loaders(fold, slide_labels, input_mode: str, num_workers: int):
    train_ds, val_ds, test_ds = build_mil_datasets(fold, slide_labels, input_mode)

    def loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=MIL_BATCH_SIZE,
            shuffle=shuffle,
            collate_fn=collate_bags,
            num_workers=num_workers,
        )

    return (
        loader(train_ds, True),
        loader(val_ds, False),
        loader(test_ds, False),
        (train_ds, val_ds, test_ds),
    )


def run_fold(
    fold_idx: int,
    slide_labels: dict,
    mode: str,
    ckpt_dir: Path,
    device: str,
    num_workers: int,
    seed: int,
) -> dict:
    arch, input_mode = split_mode(mode)
    fold = load_fold(fold_idx)
    train_loader, val_loader, test_loader, datasets = make_loaders(
        fold, slide_labels, input_mode, num_workers
    )
    train_ds, val_ds, test_ds = datasets

    print(f"\n{'=' * 60}")
    print(
        f"MIL [{mode}] fold {fold_idx:04d} | train={len(train_ds)} | "
        f"val={len(val_ds)} | test={len(test_ds)} slides"
    )

    if arch == "abmil":
        model = train_abmil_fold(
            fold_idx,
            input_mode,
            train_loader,
            val_loader,
            ckpt_dir=ckpt_dir,
            device=device,
            base_seed=seed,
        )
        result = evaluate_abmil_fold(model, test_loader, device=device)
    else:
        variant = arch.split("_")[1]           # 'sb' or 'mb'
        model = train_clam_fold(
            fold_idx,
            variant,
            input_mode,
            train_loader,
            val_loader,
            ckpt_dir=ckpt_dir,
            device=device,
            base_seed=seed,
        )
        result = evaluate_clam_fold(model, test_loader, device=device)

    print(
        f"  Test slide {result['wsi_ids'][0]} | label={result['labels'][0]} | "
        f"pred={result['preds'][0]} | P(CKD)={result['probs'][0]:.3f}"
    )
    return result


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    slide_labels = load_slide_labels()
    n_folds = count_folds()
    fold_indices = range(n_folds) if args.all_folds else [args.fold]

    ckpt_dir = CHECKPOINT_DIR / "mil" / f"seed_{args.seed}" / args.mode

    fold_results = [
        run_fold(
            fold_idx,
            slide_labels,
            args.mode,
            ckpt_dir,
            args.device,
            args.num_workers,
            args.seed,
        )
        for fold_idx in fold_indices
    ]

    if not (args.all_folds and len(fold_results) == n_folds):
        return

    metrics, preds, probs, labels = aggregate_loocv_results(fold_results)
    print_mil_summary(metrics, preds, probs, labels)

    out_dir = RESULTS_DIR / "mil" / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"results_mil_{args.mode}.json"
    out_path.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "seed": args.seed,
                "metrics": metrics,
                "per_fold": fold_results,
            },
            indent=2,
        )
    )
    print(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
