"""
Spot-level expression table.

The table produced by ``preprocessing/build_spot_dataset.py`` holds one row per
Visium capture spot, with its aligned histology patch and the log1p(CP10K)
value of every marker in the panel. See docs/data.md for the full schema.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from secondoe.config import (
    ALL_GENES,
    ATN_GENES,
    FIBROSIS_GENES,
    MIN_GENES_DETECTED,
    MIN_TOTAL_COUNTS,
    SPOT_TABLE_PATH,
)

# Raw column names in the spot table, in panel order.
_RAW_GENE_COLS = (
    [f"ATN_{gene}_log1pCP10K" for gene in ATN_GENES]
    + [f"Fibrosis_{gene}_log1pCP10K" for gene in FIBROSIS_GENES]
)


def gene_columns() -> List[str]:
    """The 20 canonical gene column names, in panel order."""
    return [f"gene_{gene}" for gene in ALL_GENES]


def load_spot_table(
    csv_path: Path = SPOT_TABLE_PATH,
    min_total_counts: int = MIN_TOTAL_COUNTS,
    min_genes_detected: int = MIN_GENES_DETECTED,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load the spot table, apply spot-level quality control, and normalise names.

    Quality control keeps spots with ``total_counts >= min_total_counts`` and
    ``n_genes_by_counts >= min_genes_detected``.

    Adds a ``slide_id`` column and renames the marker columns to ``gene_<GENE>``.
    """
    if not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Spot table not found: {csv_path}\n"
            "Build it with preprocessing/build_spot_dataset.py (see docs/data.md)."
        )

    df = pd.read_csv(csv_path)

    before = len(df)
    df = df[
        (df["total_counts"] >= min_total_counts)
        & (df["n_genes_by_counts"] >= min_genes_detected)
    ].copy()
    if verbose:
        print(
            f"QC filter: {before} -> {len(df)} spots "
            f"({before - len(df)} removed; min_total_counts={min_total_counts}, "
            f"min_genes_detected={min_genes_detected})"
        )

    df["slide_id"] = df["h5ad_file"].str.replace(r"\.h5ad$", "", regex=True)
    df = df.rename(columns=dict(zip(_RAW_GENE_COLS, gene_columns())))

    return df


def filter_slides_with_labels(
    df: pd.DataFrame,
    slide_labels: Dict[str, int],
    verbose: bool = True,
) -> pd.DataFrame:
    """Keep only spots from labelled slides and attach the slide-level label."""
    before = df["slide_id"].nunique()
    df = df[df["slide_id"].isin(slide_labels)].copy()
    df["label"] = df["slide_id"].map(slide_labels)
    if verbose:
        print(f"Slides after label filter: {before} -> {df['slide_id'].nunique()}")
    return df
