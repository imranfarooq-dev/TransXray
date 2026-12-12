# TransXray

Chest X-ray classification (Normal / Pneumonia) comparing a CNN baseline (ResNet50) with two
transformers (ViT-B/16, Swin-T), with heatmaps showing what each model looked at.
Final Year Project, BS Computer Science, Islamia University Bahawalpur.

> Research prototype only. Not a medical device and not for clinical diagnosis.

## Layout

```
app/main.py              FastAPI backend (POST /predict, GET /health)
app/streamlit_app.py     Streamlit frontend
src/                     ImageProcessor, ModelWrapper, ExplainabilityEngine, EvaluationRunner, DisclaimerManager, WebApp
kaggle/train.py          GPU training script, runs as a Kaggle kernel
models/                  trained weights (resnet50.pth, vit_b16.pth, swin_t.pth) and thresholds.json
data/metrics.json        test-set metrics shown in the dashboard
tests/                   pytest suite
```

## Setup

Python 3.10 or 3.11 recommended.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt     # app + tests, linting, Kaggle CLI
```

`requirements.txt` alone is enough to run the app; the Docker image uses only that.

## Training (Kaggle GPU)

Training needs a GPU, so it runs on Kaggle where the
[chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset is already hosted.

1. Put your Kaggle API token in `~/.kaggle/kaggle.json` and set your username in `kaggle/kernel-metadata.json`.
2. Push and run: `kaggle kernels push -p kaggle`
3. Check progress: `kaggle kernels status <username>/transxray-training`
4. Download results: `kaggle kernels output <username>/transxray-training -p kaggle/output`
5. Copy the three `.pth` files and `thresholds.json` to `models/`, and `metrics.json` to `data/`.

Training fine-tunes ImageNet weights for 10 epochs per model with a class-weighted loss and
label smoothing of 0.1. The official 16-image validation split is merged into train and about 10%
is held out instead, grouped by patient so no patient's X-rays end up on both sides. Each model's
pneumonia cut-off is chosen on that validation split (the value that maximises sensitivity +
specificity - 1) and saved to `thresholds.json`; the app uses it instead of a fixed 0.5, falling
back to 0.5 if the file is missing. The 624-image test set is only used for final metrics, which
are reported at the chosen cut-off (`metrics.json`) and at 0.5 (`metrics_at_0.5.json`) for comparison.

## Running

Two terminals, both from the project root:

```
uvicorn app.main:app --port 8000
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501.

## Running with Docker

Needs Docker Desktop (or Docker Engine with the compose plugin). Put the trained weights in `models/`
and `metrics.json` in `data/` first; both folders are mounted read-only, so retraining doesn't need a rebuild.

```
docker compose up --build
```

Open http://localhost:8501. The API is also reachable at http://localhost:8000/docs.
Both ports are bound to localhost only. Stop with `Ctrl+C`, or `docker compose down`.

The image uses CPU-only PyTorch (about 1.5 GB instead of 5+ GB with CUDA).

## Explainability

| Model    | Method            | Notes |
|----------|-------------------|-------|
| ResNet50 | Grad-CAM          | last conv stage (`layer4`) |
| ViT-B/16 | Attention rollout | Abnar & Zuidema (2020), heads averaged, residual added |
| Swin-T   | Grad-CAM          | last stage; Swin's windowed attention has no global matrix to roll out |

## Tests

```
pytest --cov --cov-report=term-missing
flake8 src app tests kaggle
```

Optional local re-check of downloaded weights against the test set:

```
python -m src.evaluation_runner --data path/to/chest_xray/test
```
