"""
Access to the official CLAM implementation (Lu et al., Nat. Biomed. Eng. 2021).

CLAM is not distributed with this repository. Clone it once and either place it
at ``external/CLAM`` or point ``CLAM_REPO_PATH`` at it:

    git clone https://github.com/mahmoodlab/CLAM.git external/CLAM

The CLAM-SB / CLAM-MB architectures are used exactly as published; only the
LOOCV training loop in this repository is our own.
"""
from __future__ import annotations

import sys
from pathlib import Path

from secondoe.config import CLAM_REPO_PATH


def add_clam_to_path(repo_path: Path = CLAM_REPO_PATH) -> Path:
    """Prepend the CLAM clone to sys.path, with a helpful error if missing."""
    repo_path = Path(repo_path)
    if not (repo_path / "models" / "model_clam.py").exists():
        raise RuntimeError(
            f"CLAM repository not found at '{repo_path}'.\n"
            "Clone it with:\n"
            "    git clone https://github.com/mahmoodlab/CLAM.git external/CLAM\n"
            "or set the CLAM_REPO_PATH environment variable."
        )
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    return repo_path


def load_clam_models():
    """Return (CLAM_SB, CLAM_MB) from the official implementation."""
    add_clam_to_path()
    from models.model_clam import CLAM_MB, CLAM_SB  # noqa: E402

    return CLAM_SB, CLAM_MB


def load_instance_loss():
    """Return the SmoothTop1SVM instance loss used by CLAM (smooth-topk)."""
    try:
        from topk.svm import SmoothTop1SVM
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "smooth-topk is required by CLAM. Install it with:\n"
            "    pip install git+https://github.com/oval-group/smooth-topk.git"
        ) from exc
    return SmoothTop1SVM
