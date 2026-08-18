"""Slide-level aggregation of instance features into an AKI/CKD prediction."""

from secondoe.mil.abmil import ABMIL, build_abmil
from secondoe.mil.datasets import (
    WSIGeneDataset,
    WSIVisualDataset,
    build_mil_datasets,
    collate_bags,
)
from secondoe.mil.evaluate import (
    aggregate_loocv_results,
    evaluate_abmil_fold,
    evaluate_clam_fold,
    print_mil_summary,
)
from secondoe.mil.train_abmil import train_abmil_fold
from secondoe.mil.train_clam import build_clam, train_clam_fold

__all__ = [
    "ABMIL",
    "WSIGeneDataset",
    "WSIVisualDataset",
    "aggregate_loocv_results",
    "build_abmil",
    "build_clam",
    "build_mil_datasets",
    "collate_bags",
    "evaluate_abmil_fold",
    "evaluate_clam_fold",
    "print_mil_summary",
    "train_abmil_fold",
    "train_clam_fold",
]
