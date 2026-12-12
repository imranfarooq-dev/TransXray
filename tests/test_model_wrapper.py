import pytest
import torch

from src.model_wrapper import CLASS_NAMES, DEFAULT_THRESHOLD, ModelWrapper, decision_confidence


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


def test_threshold_from_file(tmp_path):
    (tmp_path / "thresholds.json").write_text('{"ResNet50": 0.8}')
    assert ModelWrapper("ResNet50", tmp_path).threshold == 0.8
    assert ModelWrapper("Swin-T", tmp_path).threshold == DEFAULT_THRESHOLD
    (tmp_path / "thresholds.json").write_text("not json")
    assert ModelWrapper("ResNet50", tmp_path).threshold == DEFAULT_THRESHOLD


def test_threshold_decides_label(weights_dir):
    wrapper = ModelWrapper("ResNet50", weights_dir)
    wrapper.load_model()
    x = torch.randn(1, 3, 224, 224)
    p = wrapper.predict(x).pneumonia_probability

    wrapper.threshold = max(p - 0.01, 0.0)
    assert wrapper.predict(x).label == "Pneumonia"
    wrapper.threshold = min(p + 0.01, 1.0)
    assert wrapper.predict(x).label == "Normal"


def test_decision_confidence():
    assert decision_confidence(0.8, 0.5) == pytest.approx(0.8)
    assert decision_confidence(0.2, 0.5) == pytest.approx(0.8)
    assert decision_confidence(0.8, 0.8) == pytest.approx(0.5)
    assert decision_confidence(1.0, 0.8) == pytest.approx(1.0)
    assert decision_confidence(0.0, 0.8) == pytest.approx(1.0)
