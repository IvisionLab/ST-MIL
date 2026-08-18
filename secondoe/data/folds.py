"""
Leave-one-out cross-validation folds and fold-specific z-score scalers.

One fold per slide: the held-out slide is the test set, a stratified 10% of the
remaining slides is the validation set used for early stopping, and the rest is
the training set. Marker standardisation statistics are estimated on training
slides only, so no test information leaks into the supervision targets.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from secondoe.config import FOLDS_DIR, LOOCV_SEED, SCALER_DIR, VAL_FRACTION
from secondoe.data.spots import gene_columns


@dataclass
class Fold:
    fold_idx: int
    test_slide: str
    val_slides: List[str]
    train_slides: List[str]
    label_map: Dict[str, int]


def count_folds(folds_dir: Path = FOLDS_DIR) -> int:
    """Number of folds already generated on disk."""
    return len(list(Path(folds_dir).glob("fold_*.json")))


def _stratified_val_split(
    slides: List[str],
    labels: Dict[str, int],
    val_fraction: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    """Split slides into (train, val) preserving class proportions."""
    y = [labels[s] for s in slides]
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_fraction, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(slides, y))
    return [slides[i] for i in train_idx], [slides[i] for i in val_idx]


def generate_loocv_folds(
    slide_labels: Dict[str, int],
    val_fraction: float = VAL_FRACTION,
    seed: int = LOOCV_SEED,
    folds_dir: Path = FOLDS_DIR,
) -> List[Fold]:
    """
    Generate one fold per slide and write them to ``folds_dir`` as JSON.

    The validation split of fold *i* is drawn with seed ``seed + i``, so folds
    are reproducible and independent of the order in which they are run.
    """
    folds_dir = Path(folds_dir)
    folds_dir.mkdir(parents=True, exist_ok=True)

    all_slides = sorted(slide_labels)
    folds: List[Fold] = []

    for idx, test_slide in enumerate(all_slides):
        remaining = [s for s in all_slides if s != test_slide]
        train_slides, val_slides = _stratified_val_split(
            remaining, slide_labels, val_fraction, seed + idx
        )
        fold = Fold(
            fold_idx=idx,
            test_slide=test_slide,
            val_slides=val_slides,
            train_slides=train_slides,
            label_map=slide_labels,
        )
        folds.append(fold)
        _save_fold(fold, folds_dir)

    print(f"Generated {len(folds)} LOOCV folds -> {folds_dir}")
    return folds


def _save_fold(fold: Fold, folds_dir: Path) -> None:
    payload = {
        "fold_idx": fold.fold_idx,
        "test_slide": fold.test_slide,
        "val_slides": fold.val_slides,
        "train_slides": fold.train_slides,
        "label_map": fold.label_map,
    }
    (folds_dir / f"fold_{fold.fold_idx:04d}.json").write_text(
        json.dumps(payload, indent=2)
    )


def load_fold(fold_idx: int, folds_dir: Path = FOLDS_DIR) -> Fold:
    path = Path(folds_dir) / f"fold_{fold_idx:04d}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Fold not found: {path}. Run scripts/prepare_folds.py first."
        )
    return Fold(**json.loads(path.read_text()))


# ── Fold-specific z-score scaler ───────────────────────────────────────────


def compute_and_save_scaler(
    df: pd.DataFrame,
    train_slides: List[str],
    fold_idx: int,
    gene_cols: List[str] | None = None,
    scaler_dir: Path = SCALER_DIR,
) -> Dict[str, Dict[str, float]]:
    """Estimate per-gene mean/std on training slides only and store them."""
    scaler_dir = Path(scaler_dir)
    scaler_dir.mkdir(parents=True, exist_ok=True)
    gene_cols = gene_cols or gene_columns()

    train_df = df[df["slide_id"].isin(train_slides)]
    scaler: Dict[str, Dict[str, float]] = {}

    for col in gene_cols:
        std = float(train_df[col].std())
        scaler[col] = {
            "mean": float(train_df[col].mean()),
            "std": std if std > 1e-8 else 1.0,   # guard against constant genes
        }

    (scaler_dir / f"scaler_fold_{fold_idx:04d}.json").write_text(
        json.dumps(scaler, indent=2)
    )
    return scaler


def load_scaler(
    fold_idx: int, scaler_dir: Path = SCALER_DIR
) -> Dict[str, Dict[str, float]]:
    path = Path(scaler_dir) / f"scaler_fold_{fold_idx:04d}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Scaler not found: {path}. Run scripts/prepare_folds.py first."
        )
    return json.loads(path.read_text())


def apply_scaler(
    df: pd.DataFrame,
    scaler: Dict[str, Dict[str, float]],
    gene_cols: List[str] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``z_<gene>`` column per marker."""
    df = df.copy()
    gene_cols = gene_cols or gene_columns()

    for col in gene_cols:
        df[f"z_{col}"] = (df[col] - scaler[col]["mean"]) / scaler[col]["std"]

    return df
