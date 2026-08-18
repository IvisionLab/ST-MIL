"""Per-gene Pearson correlation of the regressor on a held-out slide."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from scipy.stats import pearsonr
from torch.utils.data import DataLoader

from secondoe.config import ALL_GENES
from secondoe.regression.model import GeneRegressorMLP


@torch.inference_mode()
def evaluate_fold(
    model: GeneRegressorMLP,
    test_loader: DataLoader,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Correlate predicted and measured marker values on the test slide.

    Returns one entry per gene plus ``mean``, ``median`` and ``n_valid_genes``.
    Genes that are constant in either the prediction or the target yield NaN.
    """
    model.eval()
    all_preds, all_targets = [], []

    for features, targets, _ in test_loader:
        all_preds.append(model(features.to(device)).cpu().numpy())
        all_targets.append(targets.numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    results: Dict[str, float] = {}
    for i, gene in enumerate(ALL_GENES):
        if np.std(targets[:, i]) < 1e-6 or np.std(preds[:, i]) < 1e-6:
            results[gene] = float("nan")
        else:
            results[gene] = float(pearsonr(preds[:, i], targets[:, i])[0])

    valid = [r for r in results.values() if not np.isnan(r)]
    results["mean"] = float(np.mean(valid)) if valid else float("nan")
    results["median"] = float(np.median(valid)) if valid else float("nan")
    results["n_valid_genes"] = len(valid)

    return results


def print_evaluation(results: Dict[str, float], fold_idx: int) -> None:
    print(f"\n-- Fold {fold_idx:04d} test Pearson " + "-" * 26)
    for gene in ALL_GENES:
        value = results[gene]
        if np.isnan(value):
            print(f"  {gene:<12}   nan  (constant)")
        else:
            print(f"  {gene:<12} {value:+.3f}  " + "#" * int(max(0.0, value) * 20))
    print(
        f"  {'mean':<12} {results['mean']:+.3f}  "
        f"(over {results['n_valid_genes']}/{len(ALL_GENES)} genes)"
    )
    print(f"  {'median':<12} {results['median']:+.3f}")
