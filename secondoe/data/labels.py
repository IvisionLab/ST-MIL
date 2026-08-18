"""Slide-level AKI/CKD labels."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from secondoe.config import AKI_LABELS_PATH, CKD_LABELS_PATH, LABEL_MAP


def _read_ids(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Cohort file not found: {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_slide_labels(
    aki_path: Path = AKI_LABELS_PATH,
    ckd_path: Path = CKD_LABELS_PATH,
) -> Dict[str, int]:
    """
    Load the cohort definition: one slide ID per line, no file extension.

    Returns a mapping slide_id -> label (0 = AKI, 1 = CKD).
    """
    labels: Dict[str, int] = {}

    for slide_id in _read_ids(aki_path):
        labels[slide_id] = LABEL_MAP["AKI"]

    for slide_id in _read_ids(ckd_path):
        if slide_id in labels:
            raise ValueError(f"Slide '{slide_id}' is listed as both AKI and CKD.")
        labels[slide_id] = LABEL_MAP["CKD"]

    return labels
