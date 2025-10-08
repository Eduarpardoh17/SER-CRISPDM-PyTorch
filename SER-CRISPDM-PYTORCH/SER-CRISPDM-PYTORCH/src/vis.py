
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_curves(history: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(out_path.with_name(out_path.stem + "_loss.png"))
    plt.close()

    plt.figure()
    plt.plot(history["train_acc"], label="train")
    plt.plot(history["val_acc"], label="val")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(out_path.with_name(out_path.stem + "_acc.png"))
    plt.close()


def plot_confusion(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(include_values=True, xticks_rotation=45, colorbar=False)
    plt.tight_layout(); plt.savefig(out_path); plt.close()


def plot_bar_before_after(values_a: list[float], values_b: list[float], names: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(names))
    width = 0.35
    plt.figure()
    plt.bar(x - width/2, values_a, width, label="Sin augmentación")
    plt.bar(x + width/2, values_b, width, label="Con augmentación")
    plt.xticks(x, names)
    plt.legend(); plt.tight_layout(); plt.savefig(out_path); plt.close()
