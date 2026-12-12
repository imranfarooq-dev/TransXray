"""Streamlit rendering for the TransXray UI (FR-1, FR-4, FR-5, FR-6)."""
import base64
import io
import os

import pandas as pd
import requests
import streamlit as st

from src.disclaimer_manager import BANNER_TEXT, DISCLAIMER_TEXT, DisclaimerManager
from src.image_processor import ImageProcessor, ImageValidationError

API_URL = os.environ.get("TRANSXRAY_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_S = 30
METRIC_LABELS = {
    "accuracy": "Accuracy", "auc_roc": "AUC-ROC", "f1": "F1-score",
    "sensitivity": "Sensitivity", "specificity": "Specificity",
}


class WebApp:
    """The Streamlit page: disclaimer, upload, three-column results and the metrics tab."""

    title = "TransXray"

    def __init__(self, metrics):
        self.metrics = metrics
        self.disclaimer = DisclaimerManager(st.session_state)

    def run(self):
        """Render the whole page for this Streamlit rerun."""
        st.set_page_config(page_title=self.title, layout="wide")
        st.title(self.title)
        st.caption("Chest X-ray classification with ResNet50, ViT-B/16 and Swin-T")
        st.warning(BANNER_TEXT)

        classify_tab, metrics_tab = st.tabs(["Classify", "Performance Metrics"])
        with classify_tab:
            if self.disclaimer.is_acknowledged():
                self.render_upload_panel()
            else:
                self.render_disclaimer()
        with metrics_tab:
            self.render_metrics_tab(self.metrics)

    def render_disclaimer(self):
        """Full disclaimer with the "I Acknowledge" button (FR-6)."""
        st.subheader("Research disclaimer")
        st.write(DISCLAIMER_TEXT)
        if st.button("I Acknowledge", type="primary"):
            self.disclaimer.acknowledge()
            st.rerun()

    def render_upload_panel(self):
        """Uploader, preview and Classify button, then the results once available (FR-1)."""
        upload = st.file_uploader(
            "Upload a frontal chest X-ray (JPEG/PNG, max 10 MB)", type=["png", "jpg", "jpeg"]
        )
        if upload is None:
            st.session_state.pop("results", None)
            return

        image, error = self.read_upload(upload)
        if error:
            st.session_state.pop("results", None)
            st.error(error)
            return

        left, _ = st.columns([1, 2])
        left.image(
            image, caption=f"Uploaded image: {upload.name}", alt="Uploaded chest X-ray", width=400
        )

        if st.button("Classify", type="primary"):
            with st.spinner("Running ResNet50, ViT-B/16 and Swin-T..."):
                st.session_state["results"] = self.classify(upload)

        results = st.session_state.get("results")
        if results:
            self.render_results_panel(results)

    @staticmethod
    def read_upload(upload):
        """Validate with the same rules as the API before previewing, so a bad file shows a message, not a traceback."""
        try:
            return ImageProcessor().load_image(upload.getvalue(), upload.name), None
        except ImageValidationError as exc:
            return None, str(exc)

    @staticmethod
    def classify(upload):
        """Send the upload to the API's /predict; the per-model results, or None after showing an error."""
        try:
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": (upload.name, upload.getvalue(), upload.type)},
                timeout=REQUEST_TIMEOUT_S,
            )
        except requests.Timeout:
            st.error("Inference timed out after 30 seconds.")
            return None
        except requests.ConnectionError:
            st.error(f"Inference server is not reachable at {API_URL}. Start it with: uvicorn app.main:app")
            return None

        if response.status_code != 200:
            st.error(response.json().get("detail", "Classification failed."))
            return None
        st.toast("Classification complete")
        return response.json()["results"]

    @staticmethod
    def render_results_panel(results):
        """One column per model with label, confidence, timing and heatmap (FR-4)."""
        st.info(BANNER_TEXT)
        for column, result in zip(st.columns(len(results)), results):
            with column:
                st.markdown(f"**{result['model']}**")
                if "error" in result:
                    st.error("Result unavailable")
                    st.caption(result["error"])
                    continue

                color = "green" if result["label"] == "Normal" else "red"
                st.markdown(f"Prediction: :{color}[**{result['label']}**]")
                st.markdown(f"Confidence: {result['confidence']:.1%}")
                if "pneumonia_probability" in result:
                    st.caption(
                        f"Pneumonia probability {result['pneumonia_probability']:.1%}, "
                        f"cut-off {result['threshold']:.0%}"
                    )
                st.markdown(f"Inference time: {result['inference_ms']:.0f} ms")
                if result.get("heatmap_png"):
                    st.image(
                        io.BytesIO(base64.b64decode(result["heatmap_png"])),
                        caption=f"{result['method']} heatmap for {result['model']}: red areas influenced "
                                f"the '{result['label']}' prediction most",
                        alt=f"{result['method']} heatmap from {result['model']} overlaid on the chest X-ray, "
                            f"predicted {result['label']}",
                        width="stretch",
                    )
                else:
                    st.warning(result.get("heatmap_error", "Heatmap unavailable."))

    @staticmethod
    def render_metrics_tab(metrics):
        """Test-set metrics as a table and grouped bar chart (FR-5)."""
        if not metrics:
            st.error("Metrics unavailable. Run evaluation pipeline first.")
            return
        st.subheader("Test-set performance")
        st.caption("ResNet50 is the CNN baseline; ViT-B/16 and Swin-T are the transformer models.")
        frame = pd.DataFrame(metrics).T
        table = frame.rename(columns=METRIC_LABELS)[list(METRIC_LABELS.values())]
        st.dataframe(table.style.format("{:.3f}"), width="stretch")
        if "threshold" in frame:
            cutoffs = ", ".join(f"{name} {cut:.2f}" for name, cut in frame["threshold"].dropna().items())
            st.caption(
                f"Decision cut-offs for calling pneumonia, chosen on the validation split during training: {cutoffs}."
            )
        st.bar_chart(table.T, stack=False, height=380)
