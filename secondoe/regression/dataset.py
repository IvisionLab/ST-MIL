"""Spot-level dataset pairing UNI patch features with z-scored marker targets."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from secondoe.config import ALL_GENES, FEATURES_DIR


class SpotRegressionDataset(Dataset):
    """
    One item per capture spot: ``(feature [1024], target [20], spot_id)``.

    Features are read from one HDF5 file per slide, where ``filenames[i]`` is
    the spot ID of row *i*. Spots missing from the (already z-scored) spot table
    are skipped, which is what applies the quality-control filter here.
    """

    def __init__(
        self,
        slide_ids: List[str],
        scaled_spot_df: pd.DataFrame,
        features_dir: Path = FEATURES_DIR,
    ):
        z_cols = [f"z_gene_{gene}" for gene in ALL_GENES]
        indexed = scaled_spot_df[
            scaled_spot_df["slide_id"].isin(slide_ids)
        ].set_index("spot_id")

        features: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        spot_ids: List[str] = []

        for slide_id in slide_ids:
            h5_path = Path(features_dir) / f"{slide_id}.h5"
            if not h5_path.exists():
                raise FileNotFoundError(f"Feature file not found: {h5_path}")

            with h5py.File(h5_path, "r") as f:
                slide_features = f["features"][:]
                slide_spots = [s.decode("utf-8") for s in f["filenames"][:]]

            for feature, spot_id in zip(slide_features, slide_spots):
                if spot_id not in indexed.index:
                    continue
                features.append(feature)
                targets.append(indexed.loc[spot_id, z_cols].values.astype(np.float32))
                spot_ids.append(spot_id)

        self._features = features
        self._targets = targets
        self._spot_ids = spot_ids

    def __len__(self) -> int:
        return len(self._features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        return (
            torch.from_numpy(self._features[idx]),
            torch.from_numpy(self._targets[idx]),
            self._spot_ids[idx],
        )
