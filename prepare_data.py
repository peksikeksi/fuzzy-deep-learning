"""Prepare the CWRU bearing dataset for CNN and fuzzy models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

from utils.data import (
    DEFAULT_LABEL_ORDER,
    load_cwru_segments,
    save_numpy_splits,
    set_global_determinism,
    train_val_test_split,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment and preprocess the CWRU dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("CWRU-dataset"),
        help="Path to the downloaded CWRU dataset root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to store processed NumPy arrays.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=1024,
        help="Number of samples per vibration segment.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Segment overlap ratio (0 ≤ overlap < 1).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of segments reserved for training.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction of segments reserved for validation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for determinism.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float32",
        help="Floating-point precision for saved arrays.",
    )
    return parser.parse_args()


def _dtype_from_string(dtype: str) -> np.dtype:
    if dtype == "float32":
        return np.float32
    if dtype == "float64":
        return np.float64
    raise ValueError(f"Unsupported dtype option: {dtype}")


def main() -> None:
    args = parse_args()
    set_global_determinism(args.seed)

    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("Train and validation ratios must sum to less than 1.")

    dtype = _dtype_from_string(args.dtype)
    print(f"Loading CWRU data from {args.dataset_root}...")
    segments, labels, class_map, per_file_meta = load_cwru_segments(
        dataset_root=args.dataset_root,
        window_size=args.window_size,
        overlap=args.overlap,
        labels=DEFAULT_LABEL_ORDER,
        dtype=dtype,
    )
    print(
        "Segments prepared:",
        f"{segments.shape[0]} windows across {len(per_file_meta)} source files.",
    )

    split = train_val_test_split(
        segments,
        labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    metadata: Dict[str, object] = {
        "class_map": class_map,
        "seed": args.seed,
        "window_size": args.window_size,
        "overlap": args.overlap,
        "counts": split.counts(),
        "per_file_segments": per_file_meta,
        "dtype": args.dtype,
    }

    save_numpy_splits(split, args.output_dir, metadata=metadata)
    print(f"Saved processed arrays to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

