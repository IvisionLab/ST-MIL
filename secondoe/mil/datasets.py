"""MIL bags: one bag per slide, one instance per spot-aligned patch."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import torch
from torch.utils.data import Dataset

from secondoe.config import ALL_GENES, FEATURES_DIR, GENE_VECTORS_DIR


class WSIGeneDataset(Dataset):
    """
    Bags of second-order embeddings: (N_spots, 20) per slide.

    Predicted marker vectors are read from the fold-specific HDF5 file written
    by ``scripts/predict_markers.py``. Passing ``gene_subset`` keeps only those
    marker channels, which is how the panel ablation is run.
    """

    def __init__(
        self,
        slide_ids: List[str],
        label_map: Dict[str, int],
        fold_idx: int,
        gene_vectors_dir: Path = GENE_VECTORS_DIR,
        gene_subset: Optional[List[str]] = None,
    ):
        h5_path = Path(gene_vectors_dir) / f"fold_{fold_idx:04d}.h5"
        if not h5_path.exists():
            raise FileNotFoundError(
                f"Marker vectors not found: {h5_path}. "
                "Run scripts/predict_markers.py first."
            )

        channels = (
            None
            if gene_subset is None
            else [ALL_GENES.index(gene) for gene in gene_subset]
        )

        self._bags: List[torch.Tensor] = []
        self._labels: List[int] = []
        self._slide_ids: List[str] = []

        with h5py.File(h5_path, "r") as f:
            for slide_id in slide_ids:
                if slide_id not in f:
                    print(f"Warning: {slide_id} missing from {h5_path.name}, skipping.")
                    continue
                bag = f[slide_id]["gene_vectors"][:]
                if channels is not None:
                    bag = bag[:, channels]
                self._bags.append(torch.tensor(bag, dtype=torch.float32))
                self._labels.append(label_map[slide_id])
                self._slide_ids.append(slide_id)

    def __len__(self) -> int:
        return len(self._bags)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        return self._bags[idx], self._labels[idx], self._slide_ids[idx]


class WSIVisualDataset(Dataset):
    """Morphology-only baseline: bags of raw UNI features, (N_spots, 1024)."""

    def __init__(
        self,
        slide_ids: List[str],
        label_map: Dict[str, int],
        features_dir: Path = FEATURES_DIR,
    ):
        self._bags: List[torch.Tensor] = []
        self._labels: List[int] = []
        self._slide_ids: List[str] = []

        for slide_id in slide_ids:
            h5_path = Path(features_dir) / f"{slide_id}.h5"
            if not h5_path.exists():
                print(f"Warning: UNI features missing for {slide_id}, skipping.")
                continue

            with h5py.File(h5_path, "r") as f:
                bag = f["features"][:]

            self._bags.append(torch.tensor(bag, dtype=torch.float32))
            self._labels.append(label_map[slide_id])
            self._slide_ids.append(slide_id)

    def __len__(self) -> int:
        return len(self._bags)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        return self._bags[idx], self._labels[idx], self._slide_ids[idx]


def collate_bags(
    batch: List[Tuple[torch.Tensor, int, str]]
) -> Tuple[List[torch.Tensor], torch.Tensor, List[str]]:
    """Bags hold a variable number of spots, so they stay in a list."""
    bags = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    slide_ids = [item[2] for item in batch]
    return bags, labels, slide_ids


def build_mil_datasets(
    fold,
    slide_labels: Dict[str, int],
    input_mode: str,
    gene_vectors_dir: Path = GENE_VECTORS_DIR,
    features_dir: Path = FEATURES_DIR,
    gene_subset: Optional[List[str]] = None,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Return the (train, val, test) datasets of one fold for an input mode."""
    if input_mode == "genes":
        def make(slide_ids):
            return WSIGeneDataset(
                slide_ids,
                slide_labels,
                fold.fold_idx,
                gene_vectors_dir,
                gene_subset=gene_subset,
            )
    elif input_mode == "visual":
        def make(slide_ids):
            return WSIVisualDataset(slide_ids, slide_labels, features_dir)
    else:
        raise ValueError(f"Unknown input mode: {input_mode!r}")

    return make(fold.train_slides), make(fold.val_slides), make([fold.test_slide])
