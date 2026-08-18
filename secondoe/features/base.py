"""Interface every patch encoder must implement."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch


class ExtractorBase(ABC):
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    @abstractmethod
    def load_model(self) -> None:
        """Download/instantiate the encoder and move it to ``self.device``."""

    @abstractmethod
    def get_transform(self):
        """Torchvision transform applied to each patch before encoding."""

    @abstractmethod
    def extract(self, patches: torch.Tensor) -> np.ndarray:
        """Encode a batch of transformed patches into embeddings."""

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Dimensionality of the produced embedding."""
