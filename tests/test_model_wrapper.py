import pytest
import torch

from src.model_wrapper import CLASS_NAMES, ModelWrapper


def test_load_and_predict(weights_dir):
    wrapper = ModelWrapper("ResNet50", weights_dir)
    wrapper.load_model()
    assert not wrapper.model.training

    pred = wrapper.predict(torch.randn(1, 3, 224, 224))
    assert pred.label in CLASS_NAMES
    assert pred.label == CLASS_NAMES[pred.class_index]
    assert 0.5 <= pred.confidence <= 1.0
    assert pred.inference_ms > 0


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        ModelWrapper("Swin-T", tmp_path).load_model()


def test_unknown_model():
    with pytest.raises(ValueError):
        ModelWrapper("VGG16")


def test_predict_before_load():
    with pytest.raises(RuntimeError):
        ModelWrapper("ResNet50").predict(torch.zeros(1, 3, 224, 224))
