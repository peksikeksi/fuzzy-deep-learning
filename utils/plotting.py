from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt


def plot_training_curves(
    history: Dict[str, list],
    output_path: Path | str,
    title: str = "Istorija obuke",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))

    if "accuracy" in history and "val_accuracy" in history:
        plt.subplot(1, 2, 1)
        plt.plot(history["accuracy"], label="Obuka")
        plt.plot(history["val_accuracy"], label="Validacija")
        plt.title("Tačnost")
        plt.xlabel("Epoha")
        plt.ylabel("Tačnost")
        plt.legend()

    if "loss" in history and "val_loss" in history:
        plt.subplot(1, 2, 2)
        plt.plot(history["loss"], label="Obuka")
        plt.plot(history["val_loss"], label="Validacija")
        plt.title("Gubitak")
        plt.xlabel("Epoha")
        plt.ylabel("Gubitak")
        plt.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

