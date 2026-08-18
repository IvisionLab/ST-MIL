"""
Central configuration: paths, marker panel, and hyperparameters.

Every path can be overridden with an environment variable, so the repository
works unchanged on any machine:

    SECONDOE_DATA_DIR     inputs (spot table, patches, UNI features)
    SECONDOE_OUTPUT_DIR   everything produced by a run
    SECONDOE_WSI_DIR      whole-slide images (figures only)
    CLAM_REPO_PATH        local clone of mahmoodlab/CLAM
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_path(var: str, default: Path) -> Path:
    return Path(os.environ.get(var, default)).expanduser()


# ── Inputs (not distributed — see docs/data.md) ────────────────────────────
DATA_DIR        = _env_path("SECONDOE_DATA_DIR", PROJECT_ROOT / "data")
SPOT_TABLE_PATH = DATA_DIR / "dataset_spot_patch_gene.csv"
PATCHES_DIR     = DATA_DIR / "patches"
FEATURES_DIR    = DATA_DIR / "features"
WSI_DIR         = _env_path("SECONDOE_WSI_DIR", DATA_DIR / "wsi")

COHORT_DIR      = _env_path("SECONDOE_COHORT_DIR", PROJECT_ROOT / "cohort")
AKI_LABELS_PATH = COHORT_DIR / "aki.txt"
CKD_LABELS_PATH = COHORT_DIR / "ckd.txt"

# ── Outputs ────────────────────────────────────────────────────────────────
OUTPUT_DIR          = _env_path("SECONDOE_OUTPUT_DIR", PROJECT_ROOT / "outputs")
FOLDS_DIR           = OUTPUT_DIR / "folds"
SCALER_DIR          = OUTPUT_DIR / "scalers"
CHECKPOINT_DIR      = OUTPUT_DIR / "checkpoints"
REGRESSION_CKPT_DIR = CHECKPOINT_DIR / "regression"
GENE_VECTORS_DIR    = OUTPUT_DIR / "gene_vectors"
RESULTS_DIR         = OUTPUT_DIR / "results"

# ── External dependency: official CLAM implementation (GPL-3.0) ────────────
CLAM_REPO_PATH = _env_path("CLAM_REPO_PATH", PROJECT_ROOT / "external" / "CLAM")

# ── Marker panel (Sec. II of the paper) ────────────────────────────────────
ATN_GENES = [
    "HAVCR1", "LCN2", "SPP1", "CLU", "CST3", "IGFBP7", "TIMP2", "FABP1",
]

FIBROSIS_GENES = [
    "COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN", "FAP",
    "ACTA2", "SPARC", "DCN", "LUM", "COL14A1", "PDGFRA",
]

ALL_GENES = ATN_GENES + FIBROSIS_GENES
NUM_GENES = len(ALL_GENES)                 # 20

# ── Spot quality control ───────────────────────────────────────────────────
MIN_TOTAL_COUNTS   = 1000   # discard spots with fewer total UMI counts
MIN_GENES_DETECTED = 5      # discard spots with fewer genes detected

# ── Cross-validation ───────────────────────────────────────────────────────
LOOCV_SEED   = 42     # fixes the stratified validation split of every fold
VAL_FRACTION = 0.10   # fraction of the training slides held out for early stopping
LABEL_MAP    = {"AKI": 0, "CKD": 1}

# Seeds used for the five repetitions reported in the paper
EXPERIMENT_SEEDS = [123, 456, 789, 111, 999]

# ── Gene regressor ─────────────────────────────────────────────────────────
FEATURE_DIM             = 1024   # UNI ViT-L embedding size
REGRESSION_LR           = 1e-4
REGRESSION_WD           = 1e-5
REGRESSION_BATCH        = 512
REGRESSION_EPOCHS       = 100
REGRESSION_LAMBDA       = 0.5    # weight of the (1 - Pearson) term
EARLY_STOPPING_PATIENCE = 10

# ── MIL aggregators ────────────────────────────────────────────────────────
ABMIL_LR     = 1e-4
ABMIL_WD     = 1e-4
ABMIL_EPOCHS = 100

CLAM_LR              = 2e-4
CLAM_WD              = 1e-5
CLAM_EPOCHS          = 100
INSTANCE_LOSS_WEIGHT = 0.3   # total_loss = bag_loss + weight * instance_loss
K_SAMPLE             = 8     # patches sampled per bag for the instance loss
