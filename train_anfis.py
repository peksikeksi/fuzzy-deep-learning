"""Train a lightweight ANFIS classifier using statistical features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import csv

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import kurtosis, skew
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from utils.anfis import AnfisLayer, build_anfis_classifier
from utils.data import (
    DEFAULT_LABEL_ORDER,
    load_cwru_segments,
    set_global_determinism,
    train_val_test_split,
)
from utils.modeling import evaluate_model

FEATURE_NAMES = ["rms", "kurtosis", "skewness", "crest_factor"]
FEATURE_LABELS_SR = {
    "rms": "RMS",
    "kurtosis": "Kurtoza",
    "skewness": "Koeficijent asimetrije",
    "crest_factor": "Faktor vrha",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Sugeno-type ANFIS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("CWRU-dataset"),
        help="Path to raw CWRU dataset (MAT files).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory with existing processed arrays (for metadata).",
    )
    parser.add_argument(
        "--save-features",
        type=Path,
        default=Path("data/processed/anfis_features.npz"),
        help="Where to cache extracted statistical features.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("plots"),
        help="Directory for interpretability plots.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory for ANFIS metrics JSON.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/anfis"),
        help="Directory to store ANFIS weights.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--num-memberships", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def compute_stat_features(segments: np.ndarray) -> np.ndarray:
    eps = 1e-6
    rms = np.sqrt(np.mean(np.square(segments), axis=1) + eps)
    kurt = kurtosis(segments, axis=1, fisher=False, bias=False)
    skewness = skew(segments, axis=1, bias=False)
    crest = np.max(np.abs(segments), axis=1) / (rms + eps)
    features = np.stack([rms, kurt, skewness, crest], axis=1)
    return features.astype(np.float32)


def plot_memberships(
    layer: AnfisLayer,
    feature_ranges: np.ndarray,
    output_dir: Path,
) -> None:
    params = layer.get_membership_params().numpy()  # (F, M, 2)
    output_dir.mkdir(parents=True, exist_ok=True)

    for feature_idx, name in enumerate(FEATURE_NAMES):
        feature_min, feature_max = feature_ranges[feature_idx]
        xs = np.linspace(feature_min, feature_max, 400)
        plt.figure(figsize=(6, 4))
        for mf_idx, (mu, sigma) in enumerate(params[feature_idx]):
            sigma = max(sigma, 1e-6)
            curve = np.exp(-np.square(xs - mu) / (2.0 * sigma**2))
            plt.plot(xs, curve, label=f"MF {mf_idx}")
        label = FEATURE_LABELS_SR.get(name, name)
        plt.title(f"Funkcije pripadnosti za {label}")
        plt.xlabel(f"{label} (standardizovano)")
        plt.ylabel("Stepen pripadnosti")
        plt.ylim(0, 1.05)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"anfis_memberships_{name}.png", dpi=150)
        plt.close()


def save_rule_parameters(layer: AnfisLayer, output_path: Path) -> None:
    consequents, bias = layer.get_rule_consequents()
    sigma_tensor = keras.backend.softplus(layer.raw_sigma) + layer.epsilon
    payload = {
        "mu": layer.mu.numpy().tolist(),
        "sigma": sigma_tensor.numpy().tolist(),
        "consequents": consequents.numpy().tolist(),
        "bias": bias.numpy().tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def update_results_summary(
    summary_path: Path,
    model_name: str,
    accuracy: float,
    macro_f1: float,
    notes: str = "",
    interpretability: str = "",
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    if summary_path.exists():
        with summary_path.open("r", newline="", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                if row.get("model") != model_name:
                    rows.append(row)
    rows.append(
        {
            "model": model_name,
            "accuracy": f"{accuracy:.4f}",
            "macro_f1": f"{macro_f1:.4f}",
            "notes": notes,
            "interpretability": interpretability,
        }
    )
    with summary_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["model", "accuracy", "macro_f1", "notes", "interpretability"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_split_settings(
    processed_dir: Path, fallback_seed: int
) -> Tuple[int, float, float, float, int]:
    metadata_path = processed_dir / "metadata.json"
    if not metadata_path.exists():
        return 1024, 0.5, 0.7, 0.15, fallback_seed

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    window_size = int(metadata.get("window_size", 1024))
    overlap = float(metadata.get("overlap", 0.5))
    counts = metadata.get("counts", {})
    total = sum(counts.values()) or 1
    train_ratio = counts.get("train", 0) / total
    val_ratio = counts.get("val", 0) / total
    seed = int(metadata.get("seed", fallback_seed))
    return window_size, overlap, train_ratio, val_ratio, seed


def main() -> None:
    args = parse_args()
    set_global_determinism(args.seed)

    window_size, overlap, train_ratio, val_ratio, seed = _load_split_settings(
        args.processed_dir, args.seed
    )

    segments, labels, class_map, _, raw_segments = load_cwru_segments(
        dataset_root=args.dataset_root,
        window_size=window_size,
        overlap=overlap,
        labels=DEFAULT_LABEL_ORDER,
        keep_raw=True,
    )

    split = train_val_test_split(
        segments,
        labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    raw_segments = raw_segments.astype(np.float32)
    features = compute_stat_features(raw_segments)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(features[split.train_idx])
    X_val = scaler.transform(features[split.val_idx])
    X_test = scaler.transform(features[split.test_idx])

    y_train = split.y_train
    y_val = split.y_val
    y_test = split.y_test

    np.savez(
        args.save_features,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=FEATURE_NAMES,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
    )

    num_classes = len(class_map)
    model = build_anfis_classifier(
        num_inputs=X_train.shape[1],
        num_classes=num_classes,
        num_memberships=args.num_memberships,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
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
    weights_path = args.model_dir / "anfis.weights.h5"
    model.save_weights(weights_path)

    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)

    metrics_payload = {
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "feature_names": FEATURE_NAMES,
        "num_memberships": args.num_memberships,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.results_dir / "anfis_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    preds = np.array(test_metrics["predictions"])
    cm = confusion_matrix(y_test, preds)
    class_labels = list(class_map.keys())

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
    plt.title("Matrica konfuzije - ANFIS")
    cm_path = args.plots_dir / "anfis_confusion_matrix.png"
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    anfis_layer = model.get_layer("anfis_layer")
    feature_ranges = np.array(
        [
            [X_train[:, idx].min(), X_train[:, idx].max()]
            for idx in range(X_train.shape[1])
        ]
    )
    plot_memberships(anfis_layer, feature_ranges, args.plots_dir)
    save_rule_parameters(anfis_layer, args.results_dir / "anfis_rules.json")
    update_results_summary(
        args.results_dir / "results_summary.csv",
        model_name="anfis",
        accuracy=test_metrics["accuracy"],
        macro_f1=test_metrics["macro_f1"],
        notes=f"{args.num_memberships} MF/feature",
        interpretability="High - rules in results/anfis_rules.json; membership plots in plots/",
    )

    print(
        f"ANFIS test accuracy: {test_metrics['accuracy']:.4f}, "
        f"macro F1: {test_metrics['macro_f1']:.4f}"
    )
    print(f"Saved ANFIS weights to {weights_path}")


if __name__ == "__main__":
    main()

