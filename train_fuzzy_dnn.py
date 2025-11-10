"""Train a fuzzy-augmented CNN on the CWRU dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from tensorflow import keras

from utils.data import set_global_determinism
from utils.modeling import (
    add_channel_dim,
    build_fuzzy_cnn,
    compile_model,
    evaluate_model,
    load_processed_data,
)
from utils.plotting import plot_training_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a fuzzy-augmented CNN model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing processed NumPy arrays.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/fuzzy"),
        help="Directory to store trained model artifacts.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("plots"),
        help="Directory to store training plots.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory to store metrics JSON.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-memberships", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--filters",
        type=int,
        nargs="+",
        default=[64, 128, 256, 256],
        help="Conv1D filters per layer (length >= 1).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout rate after convolutional stack.",
    )
    return parser.parse_args()


def save_json(data: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)


def _write_results_summary(rows: List[Dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["model", "accuracy", "macro_f1", "notes", "interpretability"]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _prepare_dataset(data_dir: Path):
    arrays, metadata = load_processed_data(data_dir)
    X_train = add_channel_dim(arrays["X_train"])
    X_val = add_channel_dim(arrays["X_val"])
    X_test = add_channel_dim(arrays["X_test"])
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata


def _validated_filters(filters: Sequence[int]) -> Tuple[int, ...]:
    if not filters:
        raise ValueError("At least one filter size must be provided.")
    cleaned = tuple(int(f) for f in filters)
    if any(f <= 0 for f in cleaned):
        raise ValueError("Filter sizes must be positive integers.")
    return cleaned


def _baseline_summary(results_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    baseline_path = results_dir / "baseline_metrics.json"
    if not baseline_path.exists():
        return rows

    baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_config = baseline_metrics.get("config", {})
    filters_note = ",".join(str(f) for f in baseline_config.get("filters", []))
    epoch_note = baseline_config.get("epochs")
    note_parts = [f"filters={filters_note}"] if filters_note else []
    if epoch_note:
        note_parts.append(f"epochs={epoch_note}")

    rows.append(
        {
            "model": "baseline_cnn",
            "accuracy": f"{baseline_metrics['test']['accuracy']:.4f}",
            "macro_f1": f"{baseline_metrics['test']['macro_f1']:.4f}",
            "notes": "; ".join(note_parts),
            "interpretability": "Low - standard CNN; inspect filters only",
        }
    )
    return rows


def main() -> None:
    args = parse_args()
    set_global_determinism(args.seed)

    if args.dropout < 0.0 or args.dropout >= 1.0:
        raise ValueError("dropout must be in [0, 1).")
    filters = _validated_filters(args.filters)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), metadata = _prepare_dataset(
        args.data_dir
    )

    num_classes = int(np.max(y_train)) + 1
    input_shape = X_train.shape[1:]

    model = build_fuzzy_cnn(
        input_shape,
        num_classes=num_classes,
        num_memberships=args.num_memberships,
        filters=filters,
        dropout=args.dropout,
    )
    compile_model(model, learning_rate=args.learning_rate)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=args.patience,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.model_dir / "fuzzy_cnn.weights.h5"
    model.save_weights(weights_path)

    history_path = args.model_dir / "fuzzy_history.json"
    save_json(history.history, history_path)

    plot_training_curves(
        history.history,
        output_path=args.plots_dir / "fuzzy_training.png",
        title="Istorija obuke - Fuzzy CNN",
    )

    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)

    config = {
        "filters": list(filters),
        "dropout": args.dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "num_memberships": args.num_memberships,
    }
    metrics_payload = {
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "metadata": metadata,
        "num_memberships": args.num_memberships,
        "config": config,
    }
    save_json(metrics_payload, args.results_dir / "fuzzy_metrics.json")

    cm = confusion_matrix(y_test, np.array(test_metrics["predictions"]))
    class_labels = list(metadata.get("class_map", {}).keys()) or [
        f"class_{i}" for i in range(cm.shape[0])
    ]

    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.xlabel("Predviđeno")
    plt.ylabel("Stvarno")
    plt.title("Matrica konfuzije - Fuzzy CNN")
    cm_path = args.plots_dir / "fuzzy_confusion_matrix.png"
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    summary_rows = _baseline_summary(args.results_dir)
    summary_rows.append(
        {
            "model": "fuzzy_cnn",
            "accuracy": f"{test_metrics['accuracy']:.4f}",
            "macro_f1": f"{test_metrics['macro_f1']:.4f}",
            "notes": f"filters={','.join(str(f) for f in filters)}; memberships={args.num_memberships}",
            "interpretability": "Medium - membership curves in plots/fuzzy_memberships_channel0.png",
        }
    )
    _write_results_summary(summary_rows, args.results_dir / "results_summary.csv")

    print(f"Saved fuzzy CNN weights to {weights_path}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}, macro F1: {test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

