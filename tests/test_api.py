import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from src.disclaimer_manager import DisclaimerManager


@pytest.fixture(scope="module")
def client(weights_dir):
    mp = pytest.MonkeyPatch()
    mp.setenv("TRANSXRAY_MODELS_DIR", str(weights_dir))
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health_reports_loaded_models(client):
    body = client.get("/health").json()
    assert body["models"] == {"ResNet50": True, "ViT-B/16": False, "Swin-T": False}


def test_predict_returns_result_per_model(client, png_bytes):
    response = client.post("/predict", files={"file": ("scan.png", png_bytes, "image/png")})
    assert response.status_code == 200
    results = {r["model"]: r for r in response.json()["results"]}

    resnet = results["ResNet50"]
    assert resnet["label"] in ("Normal", "Pneumonia")
    assert 0 <= resnet["confidence"] <= 1
    assert resnet["method"] == "Grad-CAM"
    overlay = Image.open(io.BytesIO(base64.b64decode(resnet["heatmap_png"])))
    assert max(overlay.size) <= 512

    # missing weights show up per model without failing the request
    assert "Model weights not found" in results["Swin-T"]["error"]
    assert "Model weights not found" in results["ViT-B/16"]["error"]


@pytest.mark.parametrize("name, data, status", [
    ("notes.txt", b"hello", 415),
    ("scan.png", b"\x89PNG broken", 400),
])
def test_predict_rejects_bad_uploads(client, name, data, status):
    response = client.post("/predict", files={"file": (name, data, "application/octet-stream")})
    assert response.status_code == status


def test_weights_not_served(client):
    assert client.get("/models/resnet50.pth").status_code == 404


def test_disclaimer_manager_state():
    state = {}
    manager = DisclaimerManager(state)
    assert not manager.is_acknowledged()
    manager.acknowledge()
    assert manager.is_acknowledged()
    manager.reset()
    assert not manager.is_acknowledged()
