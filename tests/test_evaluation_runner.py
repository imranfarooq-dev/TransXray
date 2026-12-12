import json

import torch
from PIL import Image

from src.evaluation_runner import EvaluationRunner, load_metrics
from src.model_wrapper import ModelWrapper


def test_compute_metrics():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    y_prob = [0.1, 0.6, 0.9, 0.8, 0.4]
    m = EvaluationRunner.compute_metrics(y_true, y_pred, y_prob)
    assert m["accuracy"] == 0.6
    assert m["sensitivity"] == round(2 / 3, 4)
    assert m["specificity"] == 0.5
    assert m["f1"] == round(2 / 3, 4)
    assert m["auc_roc"] == round(5 / 6, 4)


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "nested" / "metrics.json"
    metrics = {"ResNet50": {"accuracy": 0.9}}
    EvaluationRunner.save_metrics(metrics, path)
    assert json.loads(path.read_text()) == metrics
    assert load_metrics(path) == metrics


def test_load_metrics_missing_or_broken(tmp_path):
    assert load_metrics(tmp_path / "nope.json") is None
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert load_metrics(broken) is None


def test_run_evaluation_on_folder(tmp_path, weights_dir):
    for cls, shade in (("NORMAL", 30), ("PNEUMONIA", 220)):
        folder = tmp_path / "test" / cls
        folder.mkdir(parents=True)
        for i in range(2):
            Image.new("L", (64, 64), shade + i).save(folder / f"{i}.jpeg")

    runner = EvaluationRunner(tmp_path, batch_size=4)
    model = ModelWrapper("ResNet50", weights_dir).load_model()
    torch.manual_seed(0)
    metrics = runner.run_evaluation(model, runner.dataloader())
    assert set(metrics) == {"accuracy", "auc_roc", "f1", "sensitivity", "specificity", "threshold"}
    assert all(0 <= v <= 1 for v in metrics.values())
