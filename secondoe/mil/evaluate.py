"""Per-fold evaluation and LOOCV aggregation."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from secondoe.mil.train_clam import forward_clam


def _collect(
    predict, loader: DataLoader, device: str
) -> Dict[str, list]:
    preds, probs, labels, slide_ids = [], [], [], []

    for bags, batch_labels, batch_ids in loader:
        for bag, label, slide_id in zip(bags, batch_labels, batch_ids):
            logits = predict(bag, label)
            probs.append(torch.softmax(logits, dim=0)[1].item())   # P(CKD)
            preds.append(logits.argmax().item())
            labels.append(label.item())
            slide_ids.append(slide_id)

    return {"preds": preds, "probs": probs, "labels": labels, "wsi_ids": slide_ids}


@torch.inference_mode()
def evaluate_abmil_fold(
    model, test_loader: DataLoader, device: str = "cuda"
) -> Dict[str, list]:
    """Predictions of an ABMIL model on the held-out slide of a fold."""
    model.eval()
    return _collect(lambda bag, _: model(bag.to(device))[0], test_loader, device)


@torch.inference_mode()
def evaluate_clam_fold(
    model, test_loader: DataLoader, device: str = "cuda"
) -> Dict[str, list]:
    """Predictions of a CLAM model on the held-out slide of a fold."""
    model.eval()
    return _collect(
        lambda bag, label: forward_clam(
            model, bag, label, instance_eval=False, device=device
        )[0],
        test_loader,
        device,
    )


def aggregate_loocv_results(
    fold_results: List[Dict[str, list]]
) -> Tuple[Dict[str, float], list, list, list]:
    """
    Pool the single prediction of every fold into slide-level LOOCV metrics.

    Returns ``(metrics, preds, probs, labels)``.
    """
    preds = [r["preds"][0] for r in fold_results]
    probs = [r["probs"][0] for r in fold_results]
    labels = [r["labels"][0] for r in fold_results]

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
        "f1_aki": f1_score(labels, preds, pos_label=0),
        "f1_ckd": f1_score(labels, preds, pos_label=1),
        "auroc": roc_auc_score(labels, probs),
    }
    return metrics, preds, probs, labels


def print_mil_summary(metrics: Dict[str, float], preds, probs, labels) -> None:
    print("\n-- LOOCV results " + "-" * 40)
    print(f"  Accuracy:          {metrics['accuracy']:.3f}")
    print(f"  Balanced accuracy: {metrics['balanced_accuracy']:.3f}")
    print(f"  F1 macro:          {metrics['f1_macro']:.3f}")
    print(f"  F1 AKI:            {metrics['f1_aki']:.3f}")
    print(f"  F1 CKD:            {metrics['f1_ckd']:.3f}")
    print(f"  AUROC:             {metrics['auroc']:.3f}")
    print()
    print(classification_report(labels, preds, target_names=["AKI", "CKD"]))
