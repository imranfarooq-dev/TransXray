"""Render ROC curves, confusion matrices and training curves from data/*.json for the report."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["ResNet50", "ViT-B/16", "Swin-T"]
CLASSES = ["Normal", "Pneumonia"]
THRESHOLD = 0.5


def load(name):
    return json.loads((ROOT / "data" / name).read_text())


def plot_roc(predictions, out):
    y_true = np.array(predictions["y_true"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for model in MODELS:
        scores = np.array(predictions[model])
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax.plot(fpr, tpr, label=f"{model} (AUC {roc_auc_score(y_true, scores):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves, test set (n=624)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(predictions, out):
    y_true = np.array(predictions["y_true"])
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4))
    for ax, model in zip(axes, MODELS):
        y_pred = (np.array(predictions[model]) >= THRESHOLD).astype(int)
        matrix = confusion_matrix(y_true, y_pred)
        ax.imshow(matrix, cmap="Blues")
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, count, ha="center", va="center",
                    color="white" if count > matrix.max() / 2 else "black", fontsize=13)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel="Predicted", ylabel="Actual", title=model)
    fig.suptitle(f"Confusion matrices, test set, cut-off {THRESHOLD}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_history(history, out):
    fig, (loss_ax, auc_ax) = plt.subplots(1, 2, figsize=(11, 4))
    for model in MODELS:
        epochs = [row["epoch"] for row in history[model]]
        line, = loss_ax.plot(epochs, [row["train_loss"] for row in history[model]], label=f"{model} train")
        loss_ax.plot(epochs, [row["val_loss"] for row in history[model]], color=line.get_color(),
                     linestyle="--", label=f"{model} val")
        auc_ax.plot(epochs, [row["val_auc"] for row in history[model]], label=model)
    loss_ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    auc_ax.set(xlabel="Epoch", ylabel="AUC-ROC", title="Validation AUC")
    loss_ax.legend(fontsize=8)
    auc_ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    predictions = load("predictions.json")
    plot_roc(predictions, args.out / "roc_curves.png")
    plot_confusion(predictions, args.out / "confusion_matrices.png")
    plot_history(load("history.json"), args.out / "training_curves.png")
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
