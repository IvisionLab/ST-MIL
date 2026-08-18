"""Patch feature extraction with a frozen pathology foundation model."""

from secondoe.features.base import ExtractorBase
from secondoe.features.pipeline import extract_features, load_features
from secondoe.features.uni import UNIExtractor

EXTRACTORS = {"uni": UNIExtractor}


def get_extractor(name: str, **kwargs) -> ExtractorBase:
    if name not in EXTRACTORS:
        raise ValueError(
            f"Unknown extractor '{name}'. Available: {sorted(EXTRACTORS)}"
        )
    return EXTRACTORS[name](**kwargs)


__all__ = [
    "EXTRACTORS",
    "ExtractorBase",
    "UNIExtractor",
    "extract_features",
    "get_extractor",
    "load_features",
]
