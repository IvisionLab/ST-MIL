"""
UNI (Chen et al., Nat. Med. 2024) patch encoder — frozen in all experiments.

The weights are gated on Hugging Face: request access at
https://huggingface.co/MahmoodLab/UNI and log in with ``huggingface-cli login``
before running the extraction.
"""
from __future__ import annotations

import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from torchvision import transforms

from secondoe.features.base import ExtractorBase


class UNIExtractor(ExtractorBase):
    """ViT-L/16 producing a 1024-d embedding per 224x224 patch."""

    def __init__(self, hf_repo: str = "MahmoodLab/uni", device: str = "cuda"):
        super().__init__(device)
        self.hf_repo = hf_repo
        self.model = None
        self.transform = self.get_transform()

    def load_model(self) -> None:
        weights = hf_hub_download(
            repo_id=self.hf_repo, filename="pytorch_model.bin", repo_type="model"
        )
        self.model = timm.create_model(
            "vit_large_patch16_224",
            img_size=224,
            patch_size=16,
            init_values=1e-5,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.model.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
        self.model.eval().to(self.device)

    def get_transform(self):
        return transforms.Compose(
            [
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    @torch.inference_mode()
    def extract(self, patches: torch.Tensor) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call load_model() before extract().")
        return self.model(patches.to(self.device)).cpu().numpy()

    @property
    def feature_dim(self) -> int:
        return 1024
