"""Attention-based MIL (Ilse et al., ICML 2018) with gated attention."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from secondoe.config import FEATURE_DIM, NUM_GENES


class ABMIL(nn.Module):
    """
    Input:  bag of instance features (N, input_dim)
    Output: (logits (n_classes,), attention weights (N,))

    Gated attention pools the instance embeddings into a slide representation,
    which a small head maps to the class logits.
    """

    def __init__(
        self,
        input_dim: int = NUM_GENES,
        hidden_dim: int = 128,
        attention_dim: int = 64,
        n_classes: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gated attention — Ilse et al., Eq. 9
        self.attention_V = nn.Linear(hidden_dim, attention_dim)
        self.attention_U = nn.Linear(hidden_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, bag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(bag)                        # (N, hidden_dim)

        a = self.attention_w(
            torch.tanh(self.attention_V(h)) * torch.sigmoid(self.attention_U(h))
        )                                            # (N, 1)
        a = F.softmax(a, dim=0)

        slide = (a * h).sum(dim=0)                   # (hidden_dim,)
        return self.classifier(slide), a.squeeze(1)


def build_abmil(input_mode: str) -> ABMIL:
    """
    ABMIL sized for the instance space under study.

    ``genes``  — 20-d second-order embeddings (the proposed representation).
    ``visual`` — 1024-d UNI embeddings (morphology-only baseline); the wider
    input is given a proportionally wider encoder and attention layer.
    """
    if input_mode == "genes":
        return ABMIL(input_dim=NUM_GENES, hidden_dim=128, attention_dim=64)
    if input_mode == "visual":
        return ABMIL(input_dim=FEATURE_DIM, hidden_dim=256, attention_dim=128)
    raise ValueError(f"Unknown input mode: {input_mode!r}")
