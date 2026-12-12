"""Streamlit frontend. Run from the project root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# streamlit only puts app/ on the path, so the src package needs the project root added.
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.evaluation_runner import load_metrics  # noqa: E402
from src.web_app import WebApp  # noqa: E402


@st.cache_data
def get_metrics():
    """Test-set metrics, read once and cached across reruns."""
    return load_metrics(ROOT / "data" / "metrics.json")


WebApp(get_metrics()).run()
