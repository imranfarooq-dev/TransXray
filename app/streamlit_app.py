"""Streamlit frontend. Run from the project root:  streamlit run app/streamlit_app.py"""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
# streamlit only puts app/ on the path, so the src package needs the project root added.
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.evaluation_runner import load_metrics  # noqa: E402
from src.web_app import API_URL, WebApp  # noqa: E402

# Where the trained weights live when they are not in models/ (they are too big for git).
MODELS_REPO = os.environ.get("TRANSXRAY_MODELS_REPO", "imranfarooq-dev/transxray-models")
WEIGHT_FILES = ("resnet50.pth", "vit_b16.pth", "swin_t.pth")
API_START_TIMEOUT_S = 300


def api_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{API_URL}/health", timeout=2)
        return True
    except OSError:
        return False


@st.cache_resource(show_spinner="Starting the inference server (first load takes a minute)...")
def ensure_api():
    """Start the FastAPI server in this container when none is running.

    Single-process hosts such as Streamlit Community Cloud only run this script, so the
    model server is started here, after downloading the weights if models/ is empty.
    Docker Compose and local runs with uvicorn already up are left alone.
    """
    target = urlparse(API_URL)
    if api_is_up() or target.hostname not in ("127.0.0.1", "localhost"):
        return
    models_dir = ROOT / "models"
    missing = [name for name in WEIGHT_FILES if not (models_dir / name).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        for name in missing:
            hf_hub_download(MODELS_REPO, name, local_dir=models_dir)
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", target.hostname, "--port", str(target.port or 8000)],
        cwd=ROOT,
    )
    deadline = time.time() + API_START_TIMEOUT_S
    while time.time() < deadline and not api_is_up():
        time.sleep(1)


@st.cache_data
def get_metrics():
    """Test-set metrics, read once and cached across reruns."""
    return load_metrics(ROOT / "data" / "metrics.json")


ensure_api()
WebApp(get_metrics()).run()
