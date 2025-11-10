from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat


DEFAULT_LABEL_ORDER = ("normal", "inner", "outer", "ball")


@dataclass
class TrainValTestSplit:
    """Container for segmented dataset splits."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    def counts(self) -> Dict[str, int]:
        return {
            "train": int(self.X_train.shape[0]),
            "val": int(self.X_val.shape[0]),
            "test": int(self.X_test.shape[0]),
        }


def set_global_determinism(seed: int = 42) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # type: ignore

        tf.random.set_seed(seed)
    except Exception:
        # TensorFlow is optional for data preparation; ignore if unavailable.
        pass


def _resolve_label_directories(dataset_root: Path) -> Dict[str, Path]:
    base = Path(dataset_root)
    drive_12k = base / "12k_Drive_End_Bearing_Fault_Data"
    label_dirs = {
        "normal": base / "Normal",
        "inner": drive_12k / "IR",
        "outer": drive_12k / "OR",
        "ball": drive_12k / "B",
    }
    missing = [name for name, path in label_dirs.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing expected directories for labels: {', '.join(missing)}"
        )
    return label_dirs


def _extract_drive_end_signal(mat_path: Path) -> np.ndarray:
    mat = loadmat(mat_path)
    drive_end_key = next(
        (
            key
            for key in mat.keys()
            if not key.startswith("__") and key.lower().endswith("de_time")
        ),
        None,
    )
    if drive_end_key is None:
        raise KeyError(f"Drive-end signal not found in {mat_path.name}")
    signal = np.asarray(mat[drive_end_key]).reshape(-1).astype(np.float32)
    return signal


def _segment_signal(
    signal: np.ndarray, window_size: int, overlap: float
) -> np.ndarray:
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    step = max(1, int(window_size * (1.0 - overlap)))

    if signal.shape[0] < window_size:
        # Pad with zeros if the signal is shorter than the window.
        padded = np.zeros(window_size, dtype=signal.dtype)
        padded[: signal.shape[0]] = signal
        return padded[np.newaxis, :]

    segments: List[np.ndarray] = []
    for start in range(0, signal.shape[0] - window_size + 1, step):
        segments.append(signal[start : start + window_size])
    if not segments:
        # Fallback to single padded window
        padded = np.zeros(window_size, dtype=signal.dtype)
        padded[: signal.shape[0]] = signal[: window_size]
        segments.append(padded)
    return np.stack(segments, axis=0)


def _normalize_segments(segments: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = segments.mean(axis=1, keepdims=True)
    std = segments.std(axis=1, keepdims=True)
    std = np.maximum(std, eps)
    return (segments - mean) / std


def load_cwru_segments(
    dataset_root: Path | str,
    window_size: int = 1024,
    overlap: float = 0.5,
    labels: Sequence[str] = DEFAULT_LABEL_ORDER,
    dtype: np.dtype = np.float32,
    normalize: bool = True,
    keep_raw: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], List[Dict[str, str]]]:
    """Load and segment CWRU signals into normalized windows.

    Returns:
        segments: Array of shape (n_segments, window_size)
        targets: Label indices aligned with segments
        class_map: Mapping from label text to index
        segment_meta: Per-segment metadata (file name, label)
    """

    dataset_root = Path(dataset_root)
    label_dirs = _resolve_label_directories(dataset_root)
    class_map = {name: idx for idx, name in enumerate(labels)}

    processed_segments: List[np.ndarray] = []
    raw_segments: List[np.ndarray] = []
    all_labels: List[int] = []
    segment_meta: List[Dict[str, str]] = []

    for label in labels:
        directory = label_dirs[label]
        mat_files = sorted(directory.rglob("*.mat"))
        if not mat_files:
            raise FileNotFoundError(f"No .mat files under {directory}")

        for mat_path in mat_files:
            signal = _extract_drive_end_signal(mat_path)
            segments = _segment_signal(signal, window_size, overlap)
            raw_segments.append(segments.astype(dtype))
            if normalize:
                segments = _normalize_segments(segments)
            processed_segments.append(segments.astype(dtype))
            all_labels.extend([class_map[label]] * segments.shape[0])
            segment_meta.append(
                {
                    "label": label,
                    "file": mat_path.name,
                    "segments": int(segments.shape[0]),
                    "samples": int(signal.shape[0]),
                }
            )

    X = np.concatenate(processed_segments, axis=0)
    y = np.asarray(all_labels, dtype=np.int64)
    if keep_raw:
        raw = np.concatenate(raw_segments, axis=0)
        return X, y, class_map, segment_meta, raw
    return X, y, class_map, segment_meta


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> TrainValTestSplit:
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")

    rng = np.random.default_rng(seed)
    indices = np.arange(X.shape[0])
    rng.shuffle(indices)

    train_end = int(math.floor(X.shape[0] * train_ratio))
    val_end = train_end + int(math.floor(X.shape[0] * val_ratio))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    split = TrainValTestSplit(
        X_train=X[train_idx],
        y_train=y[train_idx],
        X_val=X[val_idx],
        y_val=y[val_idx],
        X_test=X[test_idx],
        y_test=y[test_idx],
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    return split


def save_numpy_splits(
    split: TrainValTestSplit,
    output_dir: Path | str,
    metadata: Optional[Dict[str, object]] = None,
) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    np.save(out_path / "X_train.npy", split.X_train)
    np.save(out_path / "y_train.npy", split.y_train)
    np.save(out_path / "X_val.npy", split.X_val)
    np.save(out_path / "y_val.npy", split.y_val)
    np.save(out_path / "X_test.npy", split.X_test)
    np.save(out_path / "y_test.npy", split.y_test)

    if metadata is not None:
        with (out_path / "metadata.json").open("w", encoding="utf-8") as fp:
            json.dump(metadata, fp, indent=2)


