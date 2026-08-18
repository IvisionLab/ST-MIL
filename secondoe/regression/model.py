"""MLP that maps a UNI patch embedding to the 20-d marker vector."""
from __future__ import annotations

import torch
import torch.nn as nn

from secondoe.config import FEATURE_DIM, NUM_GENES


def _block(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class GeneRegressorMLP(nn.Module):
    """
    1024 -> 512 -> 256 -> 128 -> 20 regressor.

    BatchNorm, GELU and dropout follow each hidden layer. The output layer has
    no activation: the targets are unbounded z-scores.
    """

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        output_dim: int = NUM_GENES,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            _block(input_dim, 512, dropout),
            _block(512, 256, dropout),
            _block(256, 128, dropout),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
