#!/usr/bin/env python
"""
Marker-panel ablation: which channels of the second-order embedding matter?

The MIL stage is retrained from the same predicted marker vectors, keeping only
a subset of the 20 channels. Subsets are either ranked by how well each marker
is recovered by the regressor (top5/top10/top17) or defined by biology
(atn_only, fibrosis_only).

    python scripts/ablation_genes.py --all-subsets --seed 123
    python scripts/ablation_genes.py --subset atn_only
"""
from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from secondoe.config import (
    ALL_GENES,
    ATN_GENES,
    CHECKPOINT_DIR,
    FIBROSIS_GENES,
    RESULTS_DIR,
)
from secondoe.data import count_folds, load_fold, load_slide_labels
from secondoe.mil import (
    aggregate_loocv_results,
    build_mil_datasets,
    collate_bags,
    evaluate_clam_fold,
    print_mil_summary,
    train_clam_fold,
)
from secondoe.seed import set_seed

# Markers ordered by median per-gene Pearson correlation across LOOCV folds
# (see results/regression/summary.json produced by scripts/train_regressor.py).
PEARSON_ORDER = [
    "ACTA2", "DCN", "SPP1", "IGFBP7", "POSTN",       # top-5  (r > 0.30)
    "SPARC", "COL1A2", "TIMP2", "CST3", "LUM",        # top-10 (r > 0.25)
    "FN1", "FABP1", "COL14A1", "CLU", "COL1A1",       # top-15
    "COL3A1", "PDGFRA", "LCN2", "FAP", "HAVCR1",      # bottom-5
]

SUBSETS: Dict[str, List[str]] = {
    "top5": PEARSON_ORDER[:5],
    "top10": PEARSON_ORDER[:10],
    "top17": [g for g in ALL_GENES if g not in ("HAVCR1", "LCN2", "FAP")],
    "all20": ALL_GENES,
    "atn_only": ATN_GENES,
    "fibrosis_only": FIBROSIS_GENES,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--subset", choices=sorted(SUBSETS))
    group.add_argument("--all-subsets", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variant",
        choices=["sb", "mb"],
        default="mb",
        help="CLAM variant (default: mb, the best configuration)",
    )
    return parser.parse_args()


def run_subset(
    subset_name: str,
    slide_labels: Dict[str, int],
    device: str,
    seed: int,
    variant: str,
) -> dict:
    gene_subset = SUBSETS[subset_name]
    n_folds = count_folds()

    print(f"\n{'=' * 60}")
    print(
        f"Ablation '{subset_name}' | {len(gene_subset)} markers | "
        f"CLAM-{variant.upper()} | seed {seed}"
    )

    ckpt_dir = (
        CHECKPOINT_DIR / "ablation" / f"seed_{seed}" / f"clam_{variant}" / subset_name
    )

    fold_results = []
    for fold_idx in range(n_folds):
        fold = load_fold(fold_idx)
        train_ds, val_ds, test_ds = build_mil_datasets(
            fold, slide_labels, "genes", gene_subset=gene_subset
        )

        def loader(dataset, shuffle):
            return DataLoader(
                dataset, batch_size=1, shuffle=shuffle, collate_fn=collate_bags
            )

        if fold_idx % 20 == 0:
            print(f"  Fold {fold_idx:04d} / {n_folds} ...")

        model = train_clam_fold(
            fold_idx,
            variant,
            "genes",
            loader(train_ds, True),
            loader(val_ds, False),
            ckpt_dir=ckpt_dir,
            device=device,
            base_seed=seed,
            embed_dim=len(gene_subset),
        )
        fold_results.append(
            evaluate_clam_fold(model, loader(test_ds, False), device=device)
        )

    metrics, preds, probs, labels = aggregate_loocv_results(fold_results)
    print_mil_summary(metrics, preds, probs, labels)

    return {
        "subset": subset_name,
        "genes": gene_subset,
        "n_genes": len(gene_subset),
        "metrics": metrics,
        "per_fold": fold_results,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    slide_labels = load_slide_labels()
    subsets = sorted(SUBSETS) if args.all_subsets else [args.subset]

    all_results = {
        name: run_subset(name, slide_labels, args.device, args.seed, args.variant)
        for name in subsets
    }

    out_dir = RESULTS_DIR / "ablation" / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ablation_genes_clam_{args.variant}.json"

    # Merge with subsets already evaluated for this seed, so running one subset
    # at a time builds the same file as --all-subsets.
    stored = json.loads(out_path.read_text()) if out_path.exists() else {}
    stored.update(all_results)
    out_path.write_text(json.dumps(stored, indent=2))
    print(f"\nResults saved -> {out_path} ({len(stored)} subsets)")


if __name__ == "__main__":
    main()
