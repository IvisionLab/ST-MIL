"""
A tiny synthetic cohort, so the pipeline can be exercised without KPMP data.

The fixtures below write a spot table and UNI-shaped feature files for a dozen
fake slides and point the package configuration at them. Everything the tests
touch lives in pytest's temporary directory.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

ATN = ["HAVCR1", "LCN2", "SPP1", "CLU", "CST3", "IGFBP7", "TIMP2", "FABP1"]
FIBROSIS = [
    "COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "FAP",
    "ACTA2", "SPARC", "DCN", "LUM", "COL14A1", "PDGFRA",
]

N_SLIDES_PER_CLASS = 6
N_SPOTS = 40
FEATURE_DIM = 1024


def _write_cohort(root: Path) -> tuple[list, list]:
    slides = [f"S{i:02d}" for i in range(2 * N_SLIDES_PER_CLASS)]
    aki, ckd = slides[:N_SLIDES_PER_CLASS], slides[N_SLIDES_PER_CLASS:]

    cohort_dir = root / "cohort"
    cohort_dir.mkdir(parents=True, exist_ok=True)
    (cohort_dir / "aki.txt").write_text("\n".join(aki) + "\n")
    (cohort_dir / "ckd.txt").write_text("\n".join(ckd) + "\n")
    return aki, ckd


def _write_data(root: Path, aki: list, ckd: list) -> None:
    rng = np.random.default_rng(0)
    features_dir = root / "data" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for slide_id in aki + ckd:
        is_ckd = slide_id in ckd

        # A class-dependent offset in the first channels gives the pipeline a
        # signal to recover; the rest is noise.
        features = rng.normal(size=(N_SPOTS, FEATURE_DIM)).astype("float32")
        features[:, :20] += 2.0 if is_ckd else -2.0

        spot_ids = [f"{slide_id}-SPOT{j:03d}" for j in range(N_SPOTS)]
        with h5py.File(features_dir / f"{slide_id}.h5", "w") as f:
            f.create_dataset("features", data=features)
            f.create_dataset("filenames", data=np.array(spot_ids, dtype="S"))

        for spot_id in spot_ids:
            total = float(rng.integers(1200, 20000))
            row = {
                "h5ad_file": f"{slide_id}.h5ad",
                "spot_id": spot_id,
                "patch_path": f"data/patches/{slide_id}/{spot_id}.png",
                "size_patch": 224,
                "X": float(rng.integers(0, 5000)),
                "Y": float(rng.integers(0, 5000)),
                "analysis_status": "analyzed",
                "counts_source": "layers['counts']",
                "total_counts": total,
                "n_genes_by_counts": int(rng.integers(500, 6000)),
            }
            for panel, genes in (("ATN", ATN), ("Fibrosis", FIBROSIS)):
                for gene in genes:
                    count = float(rng.poisson(3))
                    row[f"{panel}_{gene}_count"] = count
                    row[f"{panel}_{gene}_log1pCP10K"] = float(
                        np.log1p(count * 1e4 / total)
                    ) + (0.5 if is_ckd else 0.0)
            rows.append(row)

    pd.DataFrame(rows).to_csv(
        root / "data" / "dataset_spot_patch_gene.csv", index=False
    )


# The cohort is built at import time, before any test module imports the
# package: secondoe.config resolves its paths from the environment once, when
# it is first imported.
_ROOT = Path(tempfile.mkdtemp(prefix="secondoe-tests-"))
_AKI, _CKD = _write_cohort(_ROOT)
_write_data(_ROOT, _AKI, _CKD)

os.environ["SECONDOE_DATA_DIR"] = str(_ROOT / "data")
os.environ["SECONDOE_COHORT_DIR"] = str(_ROOT / "cohort")
os.environ["SECONDOE_OUTPUT_DIR"] = str(_ROOT / "outputs")


@pytest.fixture(scope="session")
def cohort() -> Path:
    """Root of the synthetic cohort the package configuration points at."""
    return _ROOT


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_ROOT, ignore_errors=True)
