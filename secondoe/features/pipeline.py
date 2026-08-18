"""Encode the spot-aligned patches of one slide into a single HDF5 file."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from secondoe.features.base import ExtractorBase


class PatchDataset(Dataset):
    """All PNG patches of one slide, sorted by file name (= spot ID)."""

    def __init__(self, patches_folder: Path, transform):
        self.transform = transform
        self.patch_files = sorted(Path(patches_folder).glob("*.png"))
        if not self.patch_files:
            raise FileNotFoundError(f"No patches found in {patches_folder}")

    def __len__(self) -> int:
        return len(self.patch_files)

    def __getitem__(self, idx: int):
        patch = Image.open(self.patch_files[idx]).convert("RGB")
        return self.transform(patch), idx


def extract_features(
    extractor: ExtractorBase,
    patches_folder: Path,
    out_dir: Path,
    batch_size: int = 256,
    num_workers: int = 4,
) -> Path:
    """
    Write ``<out_dir>/<slide_id>.h5`` with datasets ``features`` (N, D) and
    ``filenames`` (N,), where row *i* is the embedding of spot ``filenames[i]``.
    """
    patches_folder = Path(patches_folder)
    dataset = PatchDataset(patches_folder, transform=extractor.transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    features = np.zeros((len(dataset), extractor.feature_dim), dtype=np.float32)
    for patches, indices in tqdm(
        loader, desc=patches_folder.name, leave=False
    ):
        features[indices.numpy()] = extractor.extract(patches)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{patches_folder.name}.h5"

    spot_ids = [p.stem for p in dataset.patch_files]
    with h5py.File(out_path, "w") as f:
        f.create_dataset("features", data=features, compression="gzip")
        f.create_dataset("filenames", data=np.array(spot_ids, dtype="S"))
        f.attrs["patches_folder"] = str(patches_folder)
        f.attrs["extractor"] = extractor.__class__.__name__
        f.attrs["feature_dim"] = extractor.feature_dim

    return out_path


def load_features(h5_path: Path) -> Tuple[np.ndarray, list, dict]:
    """Read back ``(features, spot_ids, attrs)`` from an extraction file."""
    with h5py.File(h5_path, "r") as f:
        features = f["features"][:]
        spot_ids = [name.decode("utf-8") for name in f["filenames"][:]]
        attrs = dict(f.attrs)
    return features, spot_ids, attrs
