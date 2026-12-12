"""Test-set evaluation that produces data/metrics.json (FR-5, NFR-P1).

Training on Kaggle already writes metrics.json. Running this locally re-checks the
downloaded weights against the test set on this machine:

    python -m src.evaluation_runner --data path/to/chest_xray/test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.image_processor import ImageProcessor
from src.model_wrapper import MODEL_SPECS, ModelWrapper

ROOT = Path(__file__).resolve().parents[1]


class _TestSet(Dataset):
    def __init__(self, split_dir: Path):
        self.items = [
            (path, label)
            for label, cls in enumerate(("NORMAL", "PNEUMONIA"))
            for path in sorted((split_dir / cls).iterdir())
            if path.suffix.lower() in {".jpeg", ".jpg", ".png"} and not path.name.startswith(".")
        ]
        self.processor = ImageProcessor()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(path).convert("L").convert("RGB")
        return self.processor.preprocess(image)[0], label


class EvaluationRunner:
    """Evaluates trained models on a held-out split laid out as NORMAL/ and PNEUMONIA/ folders."""

    def __init__(self, dataset_path, split="test", batch_size=32):
        self.dataset_path = Path(dataset_path)
        self.split = split
        self.batch_size = batch_size

    def dataloader(self) -> DataLoader:
        """Batches of preprocessed images and labels (0 = Normal, 1 = Pneumonia) from the split."""
        split_dir = self.dataset_path if self.dataset_path.name == self.split else self.dataset_path / self.split
        return DataLoader(_TestSet(split_dir), batch_size=self.batch_size)

    @staticmethod
    def run_evaluation(model, dataloader, threshold=0.5) -> dict:
        """Predict every batch and return the metrics at the given pneumonia cut-off."""
        model.eval()
        labels, probs = [], []
        with torch.no_grad():
            for x, y in dataloader:
                probs.append(model(x).softmax(dim=1)[:, 1])
                labels.append(y)
        y_true = torch.cat(labels).numpy()
        y_prob = torch.cat(probs).numpy()
        metrics = EvaluationRunner.compute_metrics(y_true, (y_prob >= threshold).astype(int), y_prob)
        return {**metrics, "threshold": threshold}

    @staticmethod
    def compute_metrics(y_true, y_pred, y_prob) -> dict:
        """Accuracy, AUC-ROC, F1, sensitivity and specificity, with Pneumonia as the positive class."""
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "auc_roc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "sensitivity": round(float(tp / (tp + fn)) if tp + fn else 0.0, 4),
            "specificity": round(float(tn / (tn + fp)) if tn + fp else 0.0, 4),
        }

    @staticmethod
    def save_metrics(metrics: dict, output_path) -> None:
        """Write metrics as JSON, creating the parent folder if needed."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2))


def load_metrics(path):
    """Metrics dict, or None if the file is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def main():
    """Command-line entry point: evaluate all three models and write data/metrics.json."""
    parser = argparse.ArgumentParser(description="Evaluate the trained models on the test set.")
    parser.add_argument("--data", required=True, help="chest_xray directory or its test/ subdirectory")
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--out", default=str(ROOT / "data" / "metrics.json"))
    args = parser.parse_args()

    runner = EvaluationRunner(args.data)
    loader = runner.dataloader()
    metrics = {}
    for name in MODEL_SPECS:
        wrapper = ModelWrapper(name, args.models)
        metrics[name] = runner.run_evaluation(wrapper.load_model(), loader, wrapper.threshold)
        print(name, metrics[name])
    runner.save_metrics(metrics, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
