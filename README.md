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
models/                  trained weights (resnet50.pth, vit_b16.pth, swin_t.pth), not in git
data/metrics.json        test-set metrics shown in the dashboard
sample/                  70 test-set X-rays for trying the app
tests/                   pytest suite
```

## Screenshots

![Results for a pneumonia X-ray](docs/screenshots/04_results_pneumonia.png)

More in [docs/screenshots](docs/screenshots): disclaimer, upload preview, a normal case, an invalid
upload, the metrics tab and the API docs.

## Architecture

```mermaid
flowchart LR
    U[User] -->|upload PNG/JPEG, max 10 MB| UI[Streamlit UI<br/>src/web_app.py]
    UI -->|POST /predict| API[FastAPI<br/>app/main.py]
    API --> IP[ImageProcessor<br/>validate, resize 224, normalise]
    IP --> R[ResNet50]
    IP --> V[ViT-B/16]
    IP --> S[Swin-T]
    R --> G1[Grad-CAM]
    V --> AR[Attention rollout]
    S --> G2[Grad-CAM]
    G1 & AR & G2 -->|label, confidence, heatmap PNG| API
    API -->|JSON| UI
    M[(data/metrics.json)] --> UI
```

The API loads all three models once at start-up. Each request runs every model on the same
preprocessed tensor. A model whose weights are missing returns an error entry, and a failed
heatmap is reported on its own, so neither fails the whole request. The UI shows the three
results side by side with the disclaimer, and a second tab shows the test-set metrics.

## Setup

Python 3.10 or 3.11 recommended.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt     # app + tests, linting, Kaggle CLI
```

`requirements.txt` alone is enough to run the app; the Docker image uses only that.

## Trained weights

The weights (about 525 MB) are too large for git and are attached to the
[v1.0 release](https://github.com/imranfarooq-dev/TransXray/releases/tag/v1.0) instead.
Download them into `models/`:

```
gh release download v1.0 --repo imranfarooq-dev/TransXray --pattern "*.pth" --dir models
```

Without the GitHub CLI, download `resnet50.pth`, `vit_b16.pth` and `swin_t.pth` from the release
page by hand. `SHA256SUMS` on the same page lets you check them (`sha256sum -c SHA256SUMS` from
inside `models/`).

## Training (Kaggle GPU)

Training needs a GPU, so it runs on Kaggle where the
[chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset is already hosted.

1. Put your Kaggle API token in `~/.kaggle/kaggle.json` and set your username in `kaggle/kernel-metadata.json`.
2. Push and run: `kaggle kernels push -p kaggle`
3. Check progress: `kaggle kernels status <username>/transxray-training`
4. Download results: `kaggle kernels output <username>/transxray-training -p kaggle/output`
5. Copy the three `.pth` files to `models/`, `metrics_at_0.5.json` to `data/metrics.json`,
   and `history.json` / `predictions.json` to `data/`.

Training fine-tunes ImageNet weights for 10 epochs per model with a class-weighted loss and
label smoothing of 0.1. The official 16-image validation split is merged into train and about 10%
is held out instead, grouped by patient so no patient's X-rays end up on both sides. The 624-image
test set is only used for final metrics.

## Results

Test set (624 images: 234 normal, 390 pneumonia), decision cut-off 0.5:

| Model    | Accuracy | AUC-ROC | F1    | Sensitivity | Specificity |
|----------|----------|---------|-------|-------------|-------------|
| ResNet50 | 0.931    | 0.977   | 0.947 | 0.987       | 0.838       |
| ViT-B/16 | 0.923    | 0.983   | 0.942 | 0.997       | 0.799       |
| Swin-T   | 0.915    | 0.971   | 0.936 | 0.997       | 0.778       |

All three models rank cases well (AUC 0.97-0.98) but over-call pneumonia on the test set, which is
why specificity trails sensitivity. The test images differ in appearance from the training ones, a
known property of this dataset.

![ROC curves](docs/figures/roc_curves.png)
![Confusion matrices](docs/figures/confusion_matrices.png)
![Training curves](docs/figures/training_curves.png)

The figures are generated from `data/predictions.json` and `data/history.json`; rebuild them after
retraining with `python scripts/make_figures.py`.

**Tuned cut-off (tried, not used).** The training script also picks a per-model cut-off on the
validation split (maximising sensitivity + specificity - 1) and writes it to `thresholds.json`.
Validation chose values below 0.5 for every model, but the test set needs the opposite, so test
accuracy dropped by 1-3 points at the tuned cut-offs (`data/metrics_tuned_cutoff.json`). Validation
comes from the training distribution and doesn't reflect the shift, so the app uses 0.5 and
`thresholds.json` is not shipped. The app still reads `models/thresholds.json` if one is present.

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

The image uses CPU-only PyTorch (about 2.5 GB instead of 5+ GB with CUDA). The first build takes
several minutes while it downloads PyTorch; on a CPU, one request runs all three models in about 3 s.
If a local uvicorn or Streamlit is already running on port 8000 or 8501, stop it first.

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
