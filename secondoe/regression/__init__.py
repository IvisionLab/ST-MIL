"""Gene regressor: UNI visual embedding -> 20-d transcriptomic marker vector."""

from secondoe.regression.dataset import SpotRegressionDataset
from secondoe.regression.evaluate import evaluate_fold, print_evaluation
from secondoe.regression.inference import (
    load_regressor,
    predict_slide,
    write_fold_vectors,
)
from secondoe.regression.losses import RegressionLoss, pearson_correlation
from secondoe.regression.model import GeneRegressorMLP
from secondoe.regression.train import train_fold

__all__ = [
    "GeneRegressorMLP",
    "RegressionLoss",
    "SpotRegressionDataset",
    "evaluate_fold",
    "load_regressor",
    "pearson_correlation",
    "predict_slide",
    "print_evaluation",
    "train_fold",
    "write_fold_vectors",
]
