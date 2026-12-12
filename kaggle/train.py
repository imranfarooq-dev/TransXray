"""Fine-tune ResNet50, ViT-B/16 and Swin-T on the Kaggle chest X-ray pneumonia dataset.

Runs as a Kaggle kernel on a GPU. Everything it produces goes to /kaggle/working:
the three state_dicts, thresholds.json (decision cut-off per model, chosen on the
validation split), metrics.json (test-set metrics at that cut-off),
metrics_at_0.5.json (the same at the default 0.5, for comparison), predictions.json
(test-set probabilities for ROC curves in the report) and history.json (per-epoch
losses plus run info).
"""
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LABEL_SMOOTHING = 0.1
INPUT_DIR = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# display name -> (timm architecture, weights file, peak learning rate)
MODELS = {
    "ResNet50": ("resnet50", "resnet50.pth", 3e-4),
    "ViT-B/16": ("vit_base_patch16_224", "vit_b16.pth", 5e-5),
    "Swin-T": ("swin_tiny_patch4_window7_224", "swin_t.pth", 1e-4),
}


def find_data_root():
    # The dataset ships a second copy nested inside itself; take the shallowest one.
    train_dirs = [p.parent for p in INPUT_DIR.rglob("NORMAL") if p.parent.name == "train"]
    if not train_dirs:
        raise SystemExit("Dataset not found. Attach paultimothymooney/chest-xray-pneumonia to the kernel.")
    return min(train_dirs, key=lambda p: len(p.parts)).parent


def list_split(root, split):
    paths, labels = [], []
    for label, cls in enumerate(("NORMAL", "PNEUMONIA")):
        files = sorted(
            p for p in (root / split / cls).iterdir()
            if p.suffix.lower() in {".jpeg", ".jpg", ".png"} and not p.name.startswith(".")
        )
        paths += files
        labels += [label] * len(files)
    return paths, np.array(labels)


def patient_id(path):
    # person1000_bacteria_2931.jpeg -> person1000; IM-0115-0001.jpeg and
    # IM-0011-0001-0002.jpeg -> IM-0115, IM-0011; NORMAL2-IM-1427-0001.jpeg -> NORMAL2-IM-1427
    name = path.stem
    if name.startswith("person"):
        return name.split("_")[0]
    match = re.match(r"(.*?IM-\d+)", name)
    return match.group(1) if match else name


def load_image(path):
    # Same grayscale + bilinear resize the app uses at inference, so train and serve see the same pixels.
    return np.asarray(Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))


def load_images(paths):
    # Decoding the full-size JPEGs is the slow part, so do it once up front and keep them in RAM.
    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(load_image, paths)))


class XrayDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = Image.fromarray(self.images[i]).convert("RGB")
        return self.transform(image), int(self.labels[i])


TRAIN_TF = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
EVAL_TF = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probs = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x.to(device, non_blocking=True))
        probs.append(logits.float().softmax(1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "auc_roc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "sensitivity": round(float(tp / (tp + fn)), 4),
        "specificity": round(float(tn / (tn + fp)), 4),
    }


def choose_threshold(y_true, y_prob):
    """Cut-off that maximises Youden's J (sensitivity + specificity - 1) on validation.

    Candidates are the midpoints between neighbouring scores. When several are equally
    good (common when validation is nearly separable), take the middle of that range
    rather than sitting right on the edge of one class.
    """
    scores = np.unique(y_prob)
    candidates = (scores[:-1] + scores[1:]) / 2 if len(scores) > 1 else np.array([0.5])
    pos, neg = y_prob[y_true == 1], y_prob[y_true == 0]
    j = np.array([(pos >= t).mean() + (neg < t).mean() - 1 for t in candidates])
    best = candidates[np.isclose(j, j.max())]
    return round(float((best.min() + best.max()) / 2), 4)


def train_model(arch, lr, train_loader, val_loader, class_weights, device):
    model = timm.create_model(arch, pretrained=True, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=EPOCHS * len(train_loader), pct_start=0.1
    )
    scaler = torch.amp.GradScaler()

    best_loss, best_state, history = math.inf, None, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, running, seen = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(y)
            seen += len(y)

        y_val, p_val = predict(model, val_loader, device)
        val_loss = log_loss(y_val, p_val, labels=[0, 1])
        val_auc = roc_auc_score(y_val, p_val)
        history.append({
            "epoch": epoch, "train_loss": round(running / seen, 4),
            "val_loss": round(val_loss, 4), "val_auc": round(val_auc, 4),
        })
        print(f"  epoch {epoch:2d}  train_loss {running / seen:.4f}  val_loss {val_loss:.4f}  "
              f"val_auc {val_auc:.4f}  ({time.time() - start:.0f}s)", flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, history


def write_json(name, data):
    (OUT_DIR / name).write_text(json.dumps(data, indent=2))


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU available. Enable a GPU accelerator for this kernel.")
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}  torch {torch.__version__}  timm {timm.__version__}", flush=True)

    root = find_data_root()
    train_paths, train_y = list_split(root, "train")
    val_paths, val_y = list_split(root, "val")
    test_paths, test_y = list_split(root, "test")

    # The official val split is only 16 images, too few to pick checkpoints or a cut-off on.
    # Merge it into train and hold out about 10% instead, grouped by patient: many patients
    # have several X-rays, and letting one land on both sides makes validation look easier
    # than unseen patients really are. Test stays untouched.
    all_paths, all_y = train_paths + val_paths, np.concatenate([train_y, val_y])
    groups = [patient_id(p) for p in all_paths]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    idx_train, idx_val = next(splitter.split(np.zeros(len(all_y)), all_y, groups))

    print("Loading images...", flush=True)
    images, test_images = load_images(all_paths), load_images(test_paths)
    loader_args = dict(batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
    train_loader = DataLoader(
        XrayDataset(images[idx_train], all_y[idx_train], TRAIN_TF), shuffle=True, drop_last=True, **loader_args
    )
    val_loader = DataLoader(XrayDataset(images[idx_val], all_y[idx_val], EVAL_TF), **loader_args)
    test_loader = DataLoader(XrayDataset(test_images, test_y, EVAL_TF), **loader_args)

    # Roughly 3:1 pneumonia to normal, so weight the loss to stop it leaning on the majority class.
    counts = np.bincount(all_y[idx_train], minlength=2)
    class_weights = torch.tensor(len(idx_train) / (2 * counts), dtype=torch.float32)

    run_info = {
        "gpu": gpu, "torch": torch.__version__, "timm": timm.__version__, "epochs": EPOCHS,
        "train": len(idx_train), "val": len(idx_val), "test": len(test_y),
        "train_class_counts": counts.tolist(), "val_class_counts": np.bincount(all_y[idx_val], minlength=2).tolist(),
        "train_patients": len({groups[i] for i in idx_train}), "val_patients": len({groups[i] for i in idx_val}),
        "label_smoothing": LABEL_SMOOTHING, "threshold_rule": "Youden's J on the validation split",
    }
    metrics, metrics_default, thresholds = {}, {}, {}
    predictions, history = {"y_true": test_y.tolist()}, {"run": run_info}

    for name, (arch, weights_file, lr) in MODELS.items():
        print(f"\n== {name} ({arch}) ==", flush=True)
        start = time.time()
        model, history[name] = train_model(arch, lr, train_loader, val_loader, class_weights, device)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, OUT_DIR / weights_file)

        y_val, p_val = predict(model, val_loader, device)
        thresholds[name] = choose_threshold(y_val, p_val)
        print(f"  cut-off {thresholds[name]}  val: {compute_metrics(y_val, p_val, thresholds[name])}", flush=True)

        y_true, y_prob = predict(model, test_loader, device)
        metrics[name] = {**compute_metrics(y_true, y_prob, thresholds[name]), "threshold": thresholds[name]}
        metrics_default[name] = compute_metrics(y_true, y_prob)
        predictions[name] = np.round(y_prob, 5).tolist()
        print(f"  test at cut-off: {metrics[name]}", flush=True)
        print(f"  test at 0.5:     {metrics_default[name]}  ({(time.time() - start) / 60:.1f} min)", flush=True)

        # Write after every model so a crash later on doesn't lose finished work.
        write_json("thresholds.json", thresholds)
        write_json("metrics.json", metrics)
        write_json("metrics_at_0.5.json", metrics_default)
        write_json("predictions.json", predictions)
        write_json("history.json", history)

        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
