#!/usr/bin/env python
"""
Encode every spot-aligned patch with the frozen UNI backbone.

Expects one directory of PNG patches per slide, named after the slide, each
patch named after its capture spot:

    data/patches/<slide_id>/<spot_id>.png

and writes one HDF5 file per slide to data/features/<slide_id>.h5.

    python scripts/extract_features.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from secondoe.config import FEATURES_DIR, PATCHES_DIR
from secondoe.features import extract_features, get_extractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches-dir", type=Path, default=PATCHES_DIR)
    parser.add_argument("--out-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--extractor", default="uni")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="re-encode slides already extracted"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    extractor = get_extractor(args.extractor, device=args.device)
    extractor.load_model()

    slide_dirs = sorted(p for p in Path(args.patches_dir).iterdir() if p.is_dir())
    print(f"Encoding {len(slide_dirs)} slides with {args.extractor.upper()}")

    for slide_dir in slide_dirs:
        out_path = Path(args.out_dir) / f"{slide_dir.name}.h5"
        if out_path.exists() and not args.overwrite:
            print(f"  {slide_dir.name}: already extracted, skipping")
            continue

        out_path = extract_features(
            extractor,
            slide_dir,
            args.out_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        print(f"  {slide_dir.name}: -> {out_path}")


if __name__ == "__main__":
    main()
