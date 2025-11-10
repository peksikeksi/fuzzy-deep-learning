"""Evaluate trained models and generate comparison plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Sequence

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

from utils.data import set_global_determinism
from utils.fuzzy_layer import FuzzyMembership
from utils.modeling import (
    add_channel_dim,
    build_baseline_cnn,
    build_fuzzy_cnn,
    evaluate_model,
    load_processed_data,
)
from utils.plotting import plot_training_curves
from utils.anfis import build_anfis_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline, fuzzy CNN, and ANFIS models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory with processed arrays.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing metrics JSON files.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=Path("plots"),
        help="Directory to save evaluation plots.",
    )
    parser.add_argument(
        "--baseline-model-dir",
        type=Path,
        default=Path("models/baseline"),
        help="Directory with baseline weights/history.",
    )
    parser.add_argument(
        "--fuzzy-model-dir",
        type=Path,
        default=Path("models/fuzzy"),
        help="Directory with fuzzy model weights/history.",
    )
    parser.add_argument(
        "--anfis-model-dir",
        type=Path,
        default=Path("models/anfis"),
        help="Directory with ANFIS weights.",
    )
    parser.add_argument(
        "--anfis-features",
        type=Path,
        default=Path("data/processed/anfis_features.npz"),
        help="NPZ file with ANFIS features.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def plot_confusion_matrix(cm: np.ndarray, labels: Tuple[str, ...], title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predviđeno")
    plt.ylabel("Stvarno")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def load_history_json(path: Path) -> Dict[str, list]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    from sklearn.metrics import confusion_matrix

    return confusion_matrix(y_true, y_pred)


def evaluate_cnn_model(
    builder_fn,
    weights_path: Path,
    history_path: Path,
    X_test: np.ndarray,
    y_test: np.ndarray,
    input_shape: Tuple[int, int],
    num_classes: int,
    plots_dir: Path,
    history_plot_name: str,
    history_title: str,
    confusion_plot_name: str,
    confusion_title: str,
    class_labels: Tuple[str, ...],
    **builder_kwargs,
) -> Dict[str, object]:
    model = builder_fn(input_shape, num_classes=num_classes, **builder_kwargs)
    model.load_weights(weights_path)
    metrics = evaluate_model(model, X_test, y_test)

    history = load_history_json(history_path)
    if history:
        plot_training_curves(
            history,
            plots_dir / history_plot_name,
            title=history_title,
        )

    cm = compute_confusion(y_test, np.array(metrics["predictions"]))
    plot_confusion_matrix(
        cm,
        class_labels,
        title=confusion_title,
        output_path=plots_dir / f"{confusion_plot_name}.png",
    )
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def evaluate_anfis(
    model_dir: Path,
    features_path: Path,
    results_dir: Path,
    plots_dir: Path,
    class_labels: Tuple[str, ...],
) -> Dict[str, object]:
    data = np.load(features_path)
    X_test = data["X_test"]
    y_test = data["y_test"]
    num_classes = len(class_labels)

    metrics_path = results_dir / "anfis_metrics.json"
    num_memberships = 2
    if metrics_path.exists():
        stored = json.loads(metrics_path.read_text(encoding="utf-8"))
        num_memberships = int(stored.get("num_memberships", 2))

    model = build_anfis_classifier(
        num_inputs=X_test.shape[1],
        num_classes=num_classes,
        num_memberships=num_memberships,
    )
    weights_path = model_dir / "anfis.weights.h5"
    model.load_weights(weights_path)

    metrics = evaluate_model(model, X_test, y_test)
    cm = compute_confusion(y_test, np.array(metrics["predictions"]))
    plot_confusion_matrix(
        cm,
        class_labels,
        title="Matrica konfuzije - ANFIS (procena)",
        output_path=plots_dir / "anfis_confusion_matrix_eval.png",
    )
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def save_evaluation_summary(results: Dict[str, Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def update_summary_csv(results: Dict[str, Dict[str, object]], summary_path: Path) -> None:
    header = "model,accuracy,macro_f1,notes,interpretability"
    lines = [header]
    for model_name, metrics in results.items():
        line = ",".join(
            [
                model_name,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['macro_f1']:.4f}",
                metrics.get("notes", ""),
                metrics.get("interpretability", ""),
            ]
        )
        lines.append(line)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_global_determinism(args.seed)

    arrays, metadata = load_processed_data(args.data_dir)
    X_test = add_channel_dim(arrays["X_test"])
    y_test = arrays["y_test"]
    input_shape = X_test.shape[1:]
    num_classes = int(np.max(arrays["y_train"])) + 1
    class_map = metadata.get("class_map", {})
    if isinstance(class_map, dict):
        class_labels = tuple(class_map.keys())
    else:
        class_labels = tuple(f"class_{i}" for i in range(num_classes))

    plots_dir = args.plots_dir
    results_dir = args.results_dir

    def _load_cnn_config(path: Path, default_filters: Sequence[int]) -> Dict[str, object]:
        if not path.exists():
            return {"filters": list(default_filters), "dropout": 0.3}
        record = json.loads(path.read_text(encoding="utf-8"))
        config = record.get("config", {})
        config.setdefault("filters", config.get("filters", list(default_filters)))
        return config

    baseline_config = _load_cnn_config(
        results_dir / "baseline_metrics.json", default_filters=[32, 64, 128]
    )
    baseline_filters = [int(f) for f in baseline_config.get("filters", [32, 64, 128])]
    baseline_dropout = float(baseline_config.get("dropout", 0.3))
    baseline_epochs = baseline_config.get("epochs")

    def _baseline_builder(shape, num_classes, filters=baseline_filters, dropout=baseline_dropout):
        return build_baseline_cnn(
            shape,
            num_classes=num_classes,
            filters=filters,
            dropout=dropout,
        )

    baseline_metrics = evaluate_cnn_model(
        _baseline_builder,
        args.baseline_model_dir / "baseline_cnn.weights.h5",
        args.baseline_model_dir / "baseline_history.json",
        X_test,
        y_test,
        input_shape,
        num_classes,
        plots_dir,
        history_plot_name="baseline_training_eval",
        history_title="Istorija obuke (procena) - bazni CNN",
        confusion_plot_name="baseline_confusion_matrix_eval",
        confusion_title="Matrica konfuzije - bazni CNN (procena)",
        class_labels=class_labels,
    )
    filters_note = ",".join(str(f) for f in baseline_filters)
    baseline_notes = []
    if filters_note:
        baseline_notes.append(f"filters={filters_note}")
    if baseline_epochs:
        baseline_notes.append(f"epochs={baseline_epochs}")
    baseline_metrics["notes"] = "; ".join(baseline_notes)
    baseline_metrics["interpretability"] = "Low - black-box CNN; rely on filter inspection"

    fuzzy_metrics_path = results_dir / "fuzzy_metrics.json"
    fuzzy_record = json.loads(fuzzy_metrics_path.read_text(encoding="utf-8")) if fuzzy_metrics_path.exists() else {}
    fuzzy_config = fuzzy_record.get("config", {})
    num_memberships = int(fuzzy_config.get("num_memberships", fuzzy_record.get("num_memberships", 3)))
    fuzzy_filters = [int(f) for f in fuzzy_config.get("filters", [32, 64, 128])]
    fuzzy_dropout = float(fuzzy_config.get("dropout", 0.3))

    def _fuzzy_builder(
        shape,
        num_classes,
        num_memberships=num_memberships,
        filters=fuzzy_filters,
        dropout=fuzzy_dropout,
    ):
        return build_fuzzy_cnn(
            shape,
            num_classes=num_classes,
            num_memberships=num_memberships,
            filters=filters,
            dropout=dropout,
        )

    fuzzy_metrics = evaluate_cnn_model(
        _fuzzy_builder,
        args.fuzzy_model_dir / "fuzzy_cnn.weights.h5",
        args.fuzzy_model_dir / "fuzzy_history.json",
        X_test,
        y_test,
        input_shape,
        num_classes,
        plots_dir,
        history_plot_name="fuzzy_training_eval",
        history_title="Istorija obuke (procena) - Fuzzy CNN",
        confusion_plot_name="fuzzy_confusion_matrix_eval",
        confusion_title="Matrica konfuzije - Fuzzy CNN (procena)",
        class_labels=class_labels,
    )
    fuzzy_filters_str = ",".join(str(f) for f in fuzzy_filters)
    fuzzy_metrics["notes"] = (
        f"filters={fuzzy_filters_str}; memberships={num_memberships}"
    )
    fuzzy_metrics["interpretability"] = (
        "Medium - membership curves in plots/fuzzy_memberships_channel0.png"
    )

    fuzzy_model = build_fuzzy_cnn(
        input_shape,
        num_classes=num_classes,
        num_memberships=num_memberships,
        filters=fuzzy_filters,
        dropout=fuzzy_dropout,
    )
    fuzzy_model.load_weights(args.fuzzy_model_dir / "fuzzy_cnn.weights.h5")
    fuzzy_layer = fuzzy_model.get_layer("fuzzy_membership")
    if isinstance(fuzzy_layer, FuzzyMembership):
        fuzzy_layer.visualize(
            channel=0,
            save_path=plots_dir / "fuzzy_memberships_channel0.png",
        )

    anfis_metrics = evaluate_anfis(
        args.anfis_model_dir,
        args.anfis_features,
        results_dir,
        plots_dir,
        class_labels,
    )
    metrics_path = results_dir / "anfis_metrics.json"
    anfis_memberships = 2
    if metrics_path.exists():
        anfis_memberships = int(json.loads(metrics_path.read_text(encoding="utf-8")).get("num_memberships", 2))
    anfis_metrics["notes"] = f"{anfis_memberships} MF/feature"
    anfis_metrics["interpretability"] = (
        "High - rules in results/anfis_rules.json; membership plots in plots/"
    )

    evaluation_results = {
        "baseline_cnn": baseline_metrics,
        "fuzzy_cnn": fuzzy_metrics,
        "anfis": anfis_metrics,
    }

    save_evaluation_summary(evaluation_results, results_dir / "evaluation_summary.json")
    update_summary_csv(evaluation_results, results_dir / "results_summary.csv")

    print("Evaluation complete. Summary saved to results/evaluation_summary.json")


if __name__ == "__main__":
    main()

