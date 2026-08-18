#!/usr/bin/env python
"""
Aggregate the marker-panel ablation over the experiment seeds.

Reads <results-dir>/seed_<SEED>/ablation_genes_clam_<variant>.json.

    python scripts/aggregate_ablation.py --results-dir results/ablation
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from secondoe.config import EXPERIMENT_SEEDS, RESULTS_DIR

SUBSET_ORDER = ["top5", "top10", "top17", "all20", "atn_only", "fibrosis_only"]
METRICS = ["f1_macro", "auroc", "f1_aki", "f1_ckd", "accuracy", "balanced_accuracy"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=EXPERIMENT_SEEDS)
    parser.add_argument("--variant", choices=["sb", "mb"], default="mb")
    parser.add_argument("--save-csv", action="store_true")
    return parser.parse_args()


def metrics_from_folds(fold_results: List[dict]) -> Dict[str, float]:
    preds = [r["preds"][0] for r in fold_results]
    probs = [r["probs"][0] for r in fold_results]
    labels = [r["labels"][0] for r in fold_results]
    return {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_aki": f1_score(labels, preds, pos_label=0),
        "f1_ckd": f1_score(labels, preds, pos_label=1),
        "auroc": roc_auc_score(labels, probs),
    }


def main() -> None:
    args = parse_args()

    per_seed = {}
    for seed in args.seeds:
        path = (
            args.results_dir
            / f"seed_{seed}"
            / f"ablation_genes_clam_{args.variant}.json"
        )
        if path.exists():
            per_seed[seed] = json.loads(path.read_text())
        else:
            print(f"Warning: {path} not found, skipping seed {seed}.")

    if not per_seed:
        print("No ablation results found.")
        return

    print(
        f"\nMarker-panel ablation, CLAM-{args.variant.upper()}, "
        f"{len(per_seed)} seeds {sorted(per_seed)} (mean +/- std)\n"
    )
    header = (
        f"  {'Subset':<16} {'N':>3}  {'Macro-F1':>16}  {'AUROC':>16}  "
        f"{'F1-AKI':>16}  {'F1-CKD':>16}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    rows = []
    for subset in SUBSET_ORDER:
        runs, n_genes = [], None
        for data in per_seed.values():
            entry = data.get(subset)
            if not entry or not entry.get("per_fold"):
                continue
            n_genes = entry["n_genes"]
            runs.append(metrics_from_folds(entry["per_fold"]))

        if not runs:
            print(f"  {subset:<16}  -- not found --")
            continue

        means = {k: float(np.mean([r[k] for r in runs])) for k in METRICS}
        stds = {k: float(np.std([r[k] for r in runs])) for k in METRICS}
        rows.append((subset, n_genes, means, stds))

        def cell(key: str) -> str:
            return f"{means[key]:.3f}+/-{stds[key]:.3f}"

        print(
            f"  {subset:<16} {n_genes:>3}  {cell('f1_macro'):>16}  "
            f"{cell('auroc'):>16}  {cell('f1_aki'):>16}  {cell('f1_ckd'):>16}"
        )
    print("-" * len(header))

    if args.save_csv and rows:
        csv_path = args.results_dir / "summary_ablation.csv"
        with open(csv_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["subset", "n_genes"]
                + [f"{m}_mean" for m in METRICS]
                + [f"{m}_std" for m in METRICS]
            )
            for subset, n_genes, means, stds in rows:
                writer.writerow(
                    [subset, n_genes]
                    + [f"{means[m]:.4f}" for m in METRICS]
                    + [f"{stds[m]:.4f}" for m in METRICS]
                )
        print(f"\nCSV saved -> {csv_path}")


if __name__ == "__main__":
    main()
