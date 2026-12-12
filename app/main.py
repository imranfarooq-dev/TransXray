"""FastAPI inference backend.

Run from the project root:  uvicorn app.main:app --port 8000
"""
import base64
import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.explainability_engine import ExplainabilityEngine
from src.image_processor import ImageProcessor, ImageValidationError
from src.model_wrapper import MODEL_SPECS, ModelWrapper

ROOT = Path(__file__).resolve().parents[1]
OVERLAY_MAX_PX = 512  # keeps the base64 payload small; originals can be 2000+ px

log = logging.getLogger("transxray")
processor = ImageProcessor()


def load_models(weights_dir):
    """Load every model once (NFR-R2). A missing one is recorded as an error, not a crash (FR-4)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = {}
    for name in MODEL_SPECS:
        wrapper = ModelWrapper(name, weights_dir, device)
        try:
            model = wrapper.load_model()
            loaded[name] = (wrapper, ExplainabilityEngine(model, wrapper.model_type))
        except (FileNotFoundError, RuntimeError) as exc:
            log.warning("%s not loaded: %s", name, exc)
            loaded[name] = str(exc)
    return loaded


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_models(Path(os.environ.get("TRANSXRAY_MODELS_DIR", ROOT / "models")))
    yield
    app.state.models.clear()


app = FastAPI(title="TransXray API", version="1.0", lifespan=lifespan)


def to_base64_png(image) -> str:
    """Encode a PIL image as base64 PNG text for the JSON response."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def explain_model(name, entry, tensor, display_image):
    """Prediction plus heatmap for one model, or an error entry if it failed to load."""
    if isinstance(entry, str):
        return {"model": name, "error": entry}

    wrapper, engine = entry
    pred = wrapper.predict(tensor)
    result = {
        "model": name,
        "label": pred.label,
        "confidence": round(pred.confidence, 4),
        "pneumonia_probability": round(pred.pneumonia_probability, 4),
        "threshold": wrapper.threshold,
        "inference_ms": pred.inference_ms,
        "method": "Attention rollout" if wrapper.model_type == "vit" else "Grad-CAM",
        "heatmap_png": None,
    }
    try:
        heatmap = engine.explain(tensor.to(wrapper.device), pred.class_index)
        result["heatmap_png"] = to_base64_png(engine.overlay_heatmap(heatmap, display_image))
    except Exception:  # one failed heatmap shouldn't sink the other results (FR-3)
        log.exception("Heatmap failed for %s", name)
        result["heatmap_error"] = f"Heatmap unavailable for {name}."
    return result


@app.get("/health")
def health():
    """Service status and which models loaded."""
    return {"status": "ok", "models": {name: not isinstance(entry, str) for name, entry in app.state.models.items()}}


# Plain `def` so FastAPI runs the CPU-heavy work in its threadpool instead of blocking the event loop.
@app.post("/predict")
def predict(file: UploadFile = File(...)):
    """Classify one chest X-ray (JPEG/PNG, max 10 MB) with all three models and return their heatmaps."""
    data = file.file.read(processor.max_bytes + 1)
    try:
        image = processor.load_image(data, file.filename)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))

    tensor = processor.preprocess(image)
    display_image = processor.get_thumbnail(image, OVERLAY_MAX_PX)
    # Images and results live only for this request; nothing is written to disk (NFR-S1, IR-1).
    results = [explain_model(name, entry, tensor, display_image) for name, entry in app.state.models.items()]
    return {"results": results}
