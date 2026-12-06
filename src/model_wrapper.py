"""Loading and running the three classifiers (FR-2)."""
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


class Prediction(NamedTuple):
    label: str
    confidence: float
    inference_ms: float
    class_index: int


def build_model(model_name: str) -> nn.Module:
    arch = MODEL_SPECS[model_name][0]
    return timm.create_model(arch, pretrained=False, num_classes=len(CLASS_NAMES))


class ModelWrapper:
    def __init__(self, model_name: str, weights_dir="models", device="cpu"):
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model: {model_name}")
        _, weights_file, self.model_type = MODEL_SPECS[model_name]
        self.model_name = model_name
        self.weights_path = Path(weights_dir) / weights_file
        self.device = device
        self.model = None

    def load_model(self) -> nn.Module:
        if not self.weights_path.is_file():
            raise FileNotFoundError("Model weights not found. Please check the models/ directory.")
        model = build_model(self.model_name)
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        return self.model

    def predict(self, tensor: torch.Tensor) -> Prediction:
        if self.model is None:
            raise RuntimeError(f"{self.model_name} is not loaded.")
        start = time.perf_counter()
        with torch.no_grad():
            probs = self.model(tensor.to(self.device)).softmax(dim=1)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000
        idx = int(probs.argmax())
        return Prediction(CLASS_NAMES[idx], float(probs[idx]), round(elapsed_ms, 1), idx)
