"""Apply a trained regressor to whole slides to obtain second-order embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from secondoe.config import ALL_GENES, FEATURES_DIR, REGRESSION_BATCH
from secondoe.regression.model import GeneRegressorMLP


def load_regressor(ckpt_path: Path, device: str = "cuda") -> GeneRegressorMLP:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Regressor checkpoint not found: {ckpt_path}. "
            "Run scripts/train_regressor.py first."
        )
    model = GeneRegressorMLP().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


@torch.inference_mode()
def predict_slide(
    model: GeneRegressorMLP,
    slide_id: str,
    device: str = "cuda",
    features_dir: Path = FEATURES_DIR,
    batch_size: int = REGRESSION_BATCH,
) -> Tuple[np.ndarray, List[str]]:
    """
    Predict the marker vector of every patch of one slide.

    Quality control is deliberately not applied here: the MIL bag holds one
    instance per patch, exactly as at deployment time, where no expression
    measurement exists to filter on.
    """
    h5_path = Path(features_dir) / f"{slide_id}.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"Feature file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        features = torch.tensor(f["features"][:], dtype=torch.float32)
        spot_ids = [s.decode("utf-8") for s in f["filenames"][:]]

    loader = DataLoader(TensorDataset(features), batch_size=batch_size, shuffle=False)
    preds = [model(batch.to(device)).cpu().numpy() for (batch,) in loader]
    return np.concatenate(preds, axis=0), spot_ids


def write_fold_vectors(
    model: GeneRegressorMLP,
    slide_ids: List[str],
    out_path: Path,
    fold_idx: int,
    device: str = "cuda",
    features_dir: Path = FEATURES_DIR,
    attrs: Optional[Dict] = None,
    verbose: bool = True,
) -> Path:
    """Write the predicted marker vectors of every slide for one fold."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out_path, "w") as f:
        f.attrs["fold_idx"] = fold_idx
        f.attrs["genes"] = ALL_GENES
        for key, value in (attrs or {}).items():
            f.attrs[key] = value

        for slide_id in slide_ids:
            try:
                vectors, spot_ids = predict_slide(
                    model, slide_id, device, features_dir
                )
            except FileNotFoundError as exc:
                if verbose:
                    print(f"    Warning: {exc}")
                continue
            group = f.create_group(slide_id)
            group.create_dataset("gene_vectors", data=vectors, compression="gzip")
            group.create_dataset("spot_ids", data=np.array(spot_ids, dtype="S"))

    return out_path
