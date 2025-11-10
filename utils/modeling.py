from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import classification_report, f1_score
from tensorflow import keras
from tensorflow.keras import layers

from .fuzzy_layer import FuzzyMembership


def _conv_stack(
    inputs: keras.layers.Layer,
    filters: Sequence[int],
    dropout: float,
) -> keras.layers.Layer:
    if not filters:
        raise ValueError("filters sequence must contain at least one value")

    x = inputs
    kernel_choices = [7, 5, 3]
    for idx, filters_out in enumerate(filters):
        if filters_out <= 0:
            raise ValueError("filter sizes must be positive integers")
        kernel_size = kernel_choices[min(idx, len(kernel_choices) - 1)]
        x = layers.Conv1D(
            filters_out,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
        )(x)
        x = layers.BatchNormalization()(x)
        if idx < len(filters) - 1:
            x = layers.MaxPooling1D(pool_size=2)(x)
        else:
            x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)
    return x


def load_processed_data(
    processed_dir: Path | str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Load train/val/test arrays saved by prepare_data.py."""
    processed_path = Path(processed_dir)
    arrays = {
        "X_train": np.load(processed_path / "X_train.npy"),
        "y_train": np.load(processed_path / "y_train.npy"),
        "X_val": np.load(processed_path / "X_val.npy"),
        "y_val": np.load(processed_path / "y_val.npy"),
        "X_test": np.load(processed_path / "X_test.npy"),
        "y_test": np.load(processed_path / "y_test.npy"),
    }
    metadata_path = processed_path / "metadata.json"
    metadata: Dict[str, object] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return arrays, metadata


def add_channel_dim(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr[..., np.newaxis]
    return arr


def build_baseline_cnn(
    input_shape: Tuple[int, int],
    num_classes: int,
    filters: Sequence[int] = (32, 64, 128),
    dropout: float = 0.3,
) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="vibration_segment")
    x = _conv_stack(inputs, filters, dropout)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_prob")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="baseline_cnn")
    return model


def build_fuzzy_cnn(
    input_shape: Tuple[int, int],
    num_classes: int,
    num_memberships: int = 3,
    filters: Sequence[int] = (32, 64, 128),
    dropout: float = 0.3,
) -> keras.Model:
    inputs = keras.Input(shape=input_shape, name="vibration_segment")
    x = FuzzyMembership(num_memberships=num_memberships, name="fuzzy_membership")(inputs)
    x = _conv_stack(x, filters, dropout)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_prob")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="fuzzy_cnn")
    return model


def compile_model(model: keras.Model, learning_rate: float = 1e-3) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def evaluate_model(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, object]:
    logits = model.predict(X, verbose=0)
    preds = np.argmax(logits, axis=1)
    report = classification_report(
        y, preds, output_dict=True, zero_division=0, target_names=None
    )
    macro_f1 = f1_score(y, preds, average="macro")
    metrics = {
        "accuracy": float(np.mean(preds == y)),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "predictions": preds.tolist(),
    }
    return metrics

