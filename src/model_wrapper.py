"""Loading and running the three classifiers (FR-2)."""
import json
import time
from pathlib import Path
from typing import NamedTuple

import timm
import torch
import torch.nn as nn

CLASS_NAMES = ("Normal", "Pneumonia")

# display name -> (timm architecture, weights file, explainability type)
MODEL_SPECS = {
    "ResNet50": ("resnet50", "resnet50.pth", "cnn"),
    "ViT-B/16": ("vit_base_patch16_224", "vit_b16.pth", "vit"),
    "Swin-T": ("swin_tiny_patch4_window7_224", "swin_t.pth", "swin"),
}


DEFAULT_THRESHOLD = 0.5


class Prediction(NamedTuple):
    """One model's output for one image."""

    label: str
    confidence: float
    inference_ms: float
    class_index: int
    pneumonia_probability: float


def load_threshold(weights_dir, model_name: str) -> float:
    """Pneumonia cut-off picked on the validation split during training (thresholds.json)."""
    try:
        return float(json.loads((Path(weights_dir) / "thresholds.json").read_text())[model_name])
    except (OSError, KeyError, ValueError, TypeError):
        return DEFAULT_THRESHOLD


def decision_confidence(p: float, threshold: float) -> float:
    """How far the pneumonia probability sits past the cut-off, scaled to 0.5-1.

    At a 0.5 cut-off this is just the softmax probability of the chosen class. With a
    tuned cut-off, a probability right on the line reads as 50% rather than, say, 30%
    for a "Normal" call made at p=0.7 against a cut-off of 0.8.
    """
    if p >= threshold:
        return 1.0 if threshold >= 1 else 0.5 + 0.5 * (p - threshold) / (1 - threshold)
    return 1.0 if threshold <= 0 else 0.5 + 0.5 * (threshold - p) / threshold


def build_model(model_name: str) -> nn.Module:
    """The model's architecture with a 2-class head and untrained weights."""
    arch = MODEL_SPECS[model_name][0]
    return timm.create_model(arch, pretrained=False, num_classes=len(CLASS_NAMES))


class ModelWrapper:
    """One trained classifier (ResNet50, ViT-B/16 or Swin-T): loads its weights and predicts."""

    def __init__(self, model_name: str, weights_dir="models", device="cpu"):
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model: {model_name}")
        _, weights_file, self.model_type = MODEL_SPECS[model_name]
        self.model_name = model_name
        self.weights_path = Path(weights_dir) / weights_file
        self.threshold = load_threshold(weights_dir, model_name)
        self.device = device
        self.model = None

    def load_model(self) -> nn.Module:
        """Load the trained weights in eval mode. Raises FileNotFoundError if the .pth file is missing."""
        if not self.weights_path.is_file():
            raise FileNotFoundError("Model weights not found. Please check the models/ directory.")
        model = build_model(self.model_name)
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        return self.model

    def predict(self, tensor: torch.Tensor) -> Prediction:
        """Classify a preprocessed [1, 3, 224, 224] tensor and time the forward pass."""
        if self.model is None:
            raise RuntimeError(f"{self.model_name} is not loaded.")
        start = time.perf_counter()
        with torch.no_grad():
            probs = self.model(tensor.to(self.device)).softmax(dim=1)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000
        p = float(probs[1])
        idx = int(p >= self.threshold)
        return Prediction(CLASS_NAMES[idx], decision_confidence(p, self.threshold), round(elapsed_ms, 1), idx, p)
