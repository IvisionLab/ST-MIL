#!/usr/bin/env python
"""
Aggregate the LOOCV results of every configuration over the experiment seeds
and print the paper table (console + LaTeX).

Reads <results-dir>/seed_<SEED>/results_mil_<MODE>.json.

    python scripts/aggregate_results.py                          # your own runs
    python scripts/aggregate_results.py --results-dir results/mil  # published run
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from secondoe.config import EXPERIMENT_SEEDS, RESULTS_DIR

MODES = [
    ("abmil_visual", "ABMIL", "Image"),
    ("abmil_genes", "ABMIL", "2ndOE"),
    ("clam_sb_visual", "CLAM-SB", "Image"),
    ("clam_sb_genes", "CLAM-SB", "2ndOE"),
    ("clam_mb_visual", "CLAM-MB", "Image"),
    ("clam_mb_genes", "CLAM-MB", "2ndOE"),
]

METRICS = ["f1_aki", "f1_ckd", "f1_macro", "auroc", "accuracy", "balanced_accuracy"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "mil")
    parser.add_argument("--seeds", type=int, nargs="+", default=EXPERIMENT_SEEDS)
    parser.add_argument("--save-csv", action="store_true")
    return parser.parse_args()


def seed_metrics(results_dir: Path, seed: int, mode: str) -> Optional[Dict[str, float]]:
    """Recompute the metrics of one run from its per-fold predictions."""
    path = results_dir / f"seed_{seed}" / f"results_mil_{mode}.json"
    if not path.exists():
        return None

    fold_results = json.loads(path.read_text()).get("per_fold", [])
    if not fold_results:
        return None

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


def collect(results_dir: Path, seeds: List[int]) -> List[Tuple]:
    rows = []
    for mode, arch, input_name in MODES:
        runs = [m for m in (seed_metrics(results_dir, s, mode) for s in seeds) if m]
        if not runs:
            rows.append((arch, input_name, None, None))
            continue
        means = {k: float(np.mean([r[k] for r in runs])) for k in METRICS}
        stds = {k: float(np.std([r[k] for r in runs])) for k in METRICS}
        rows.append((arch, input_name, means, stds))
    return rows


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.3f}+/-{std:.3f}"


def print_table(rows: List[Tuple], seeds: List[int]) -> None:
    print(f"\nLOOCV results over {len(seeds)} seeds {seeds} (mean +/- std)\n")
    header = (
        f"{'Architecture':<13} {'Input':<7} {'F1-AKI':>16} {'F1-CKD':>16} "
        f"{'Macro-F1':>16} {'AUROC':>16}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for arch, input_name, means, stds in rows:
        if means is None:
            print(f"{arch:<13} {input_name:<7}  -- not found --")
            continue
        print(
            f"{arch:<13} {input_name:<7} "
            f"{_fmt(means['f1_aki'], stds['f1_aki']):>16} "
            f"{_fmt(means['f1_ckd'], stds['f1_ckd']):>16} "
            f"{_fmt(means['f1_macro'], stds['f1_macro']):>16} "
            f"{_fmt(means['auroc'], stds['auroc']):>16}"
        )
    print("-" * len(header))

    # Gain of the second-order embedding over the visual baseline, in points.
    print("\n2ndOE gain over Image (percentage points)")
    for i in range(0, len(rows), 2):
        arch, _, visual, _ = rows[i]
        _, _, genes, _ = rows[i + 1]
        if visual is None or genes is None:
            continue
        gains = " | ".join(
            f"{name}: {100 * (genes[key] - visual[key]):+.1f}"
            for name, key in [
                ("F1-AKI", "f1_aki"),
                ("F1-CKD", "f1_ckd"),
                ("Macro-F1", "f1_macro"),
                ("AUROC", "auroc"),
            ]
        )
        print(f"  {arch:<9} {gains}")


def latex_table(rows: List[Tuple]) -> str:
    best_f1 = max((r[2]["f1_macro"] for r in rows if r[2]), default=0.0)
    best_auroc = max((r[2]["auroc"] for r in rows if r[2]), default=0.0)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{AKI versus CKD classification results.}",
        "\\label{tab:mil_results}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Architecture & Input & F1-AKI & F1-CKD & Macro-F1 & AUROC \\\\",
        "\\midrule",
    ]

    previous_arch = None
    for arch, input_name, means, stds in rows:
        if means is None:
            continue
        if previous_arch is not None and arch != previous_arch:
            lines.append("\\midrule")
        previous_arch = arch

        def cell(key: str, best: float) -> str:
            value = f"{means[key]:.3f}$\\pm${stds[key]:.3f}"
            return f"\\textbf{{{value}}}" if abs(means[key] - best) < 1e-4 else value

        lines.append(
            f"{arch} & {input_name} & "
            f"{means['f1_aki']:.3f}$\\pm${stds['f1_aki']:.3f} & "
            f"{means['f1_ckd']:.3f}$\\pm${stds['f1_ckd']:.3f} & "
            f"{cell('f1_macro', best_f1)} & {cell('auroc', best_auroc)} \\\\"
        )

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    rows = collect(args.results_dir, args.seeds)

    print_table(rows, args.seeds)
    print("\n" + latex_table(rows))

    if args.save_csv:
        csv_path = args.results_dir / "summary_aggregated.csv"
        with open(csv_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["architecture", "input"]
                + [f"{m}_mean" for m in METRICS]
                + [f"{m}_std" for m in METRICS]
            )
            for arch, input_name, means, stds in rows:
                if means is None:
                    continue
                writer.writerow(
                    [arch, input_name]
                    + [f"{means[m]:.4f}" for m in METRICS]
                    + [f"{stds[m]:.4f}" for m in METRICS]
                )
        print(f"\nCSV saved -> {csv_path}")


if __name__ == "__main__":
    main()
