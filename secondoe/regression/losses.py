"""Regression objective: MSE plus a Pearson-correlation term."""
from __future__ import annotations

import torch
import torch.nn as nn

from secondoe.config import REGRESSION_LAMBDA


def pearson_correlation(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean Pearson correlation across genes.

    Both tensors are (batch, num_genes); the correlation is computed per gene
    over the batch dimension and averaged.
    """
    pred = pred - pred.mean(dim=0, keepdim=True)
    target = target - target.mean(dim=0, keepdim=True)

    num = (pred * target).sum(dim=0)
    denom = (pred.norm(dim=0) * target.norm(dim=0)).clamp(min=1e-8)

    return (num / denom).mean()


class RegressionLoss(nn.Module):
    """
    ``MSE(g_hat, g) + lambda * (1 - r(g_hat, g))``.

    The MSE term penalises magnitude errors in the predicted marker values; the
    Pearson term preserves the relative expression pattern across spots.
    """

    def __init__(self, lambda_pearson: float = REGRESSION_LAMBDA):
        super().__init__()
        self.lambda_pearson = lambda_pearson
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.mse(pred, target) + self.lambda_pearson * (
            1.0 - pearson_correlation(pred, target)
        )
