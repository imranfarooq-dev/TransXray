import numpy as np
import pytest
import torch
from PIL import Image

from src.explainability_engine import ExplainabilityEngine
from src.model_wrapper import MODEL_SPECS, build_model

# Expected heatmap grid per model at 224x224 input.
GRID = {"ResNet50": (7, 7), "ViT-B/16": (14, 14), "Swin-T": (7, 7)}


@pytest.fixture(scope="module")
def tensor():
    torch.manual_seed(0)
    return torch.randn(1, 3, 224, 224)


@pytest.mark.parametrize("name", list(MODEL_SPECS))
def test_heatmap_shape_and_range(name, tensor):
    model = build_model(name).eval()
    engine = ExplainabilityEngine(model, MODEL_SPECS[name][2])
    heatmap = engine.explain(tensor, class_idx=1)

    assert heatmap.shape == GRID[name]
    assert heatmap.min() >= 0 and heatmap.max() <= 1
    assert np.isfinite(heatmap).all()
    # explaining must not leave hooks or parameter gradients behind
    assert all(p.grad is None for p in model.parameters())


def test_rollout_differs_from_uniform(tensor):
    model = build_model("ViT-B/16").eval()
    heatmap = ExplainabilityEngine(model, "vit").compute_attention_rollout(tensor)
    assert heatmap.std() > 0


def test_overlay_matches_image_size():
    engine = ExplainabilityEngine(build_model("ResNet50"), "cnn")
    image = Image.new("RGB", (320, 240), (40, 40, 40))
    heatmap = np.linspace(0, 1, 49, dtype=np.float32).reshape(7, 7)
    overlay = engine.overlay_heatmap(heatmap, image)
    assert overlay.size == image.size
    assert overlay.mode == "RGB"
    assert np.asarray(overlay).std() > 0


def test_unknown_model_type():
    with pytest.raises(ValueError):
        ExplainabilityEngine(build_model("ResNet50"), "rnn")
