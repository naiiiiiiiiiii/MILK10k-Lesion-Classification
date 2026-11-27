"""
m5_final/train_11class.py
-------------------------
Fast & robust 11-class ResNet-18 training script.
- Uses Apple Silicon GPU (mps) / CUDA / CPU fallback.
- In-memory tensor caching with safe disk fallback to prevent I/O errors.
- Fast GPU tensor augmentation & normalization.
- Inverse class weighting & discriminative learning rates.
- Validation Macro-F1 early stopping & per-class threshold tuning.
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torchvision import models

CLASSES = [
    "AKIEC", "BCC", "BEN_OTH", "BKL", "DF",
    "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"
]


def find_project_root():
    start = Path.cwd().resolve()
    for p in [start, *start.parents]:
        if (p / "data" / "milk10k" / "metadata.csv").is_file():
            return p
    raise FileNotFoundError("Could not find data/milk10k/metadata.csv in parent directories.")


ROOT = find_project_root()
DATA_DIR = ROOT / "data" / "milk10k"
IMG_DIR = DATA_DIR / "images"
GT_PATH = DATA_DIR / "supplements" / "training_gt.csv"
OUT_DIR = ROOT / "m5_final"
CACHE_DIR = OUT_DIR / "_cache"
OUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Device selection: Apple Silicon (MPS), CUDA GPU, or CPU fallback
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def prep(xb):
    """Normalizes uint8 batch (N, 3, 224, 224) to float tensor on device."""
    return (xb.to(DEVICE).float() / 255.0 - MEAN) / STD


def augment(xb):
    """GPU-side random horizontal & vertical flips."""
    n = xb.size(0)
    flip_h = torch.rand(n, 1, 1, 1, device=DEVICE) < 0.5
    xb = torch.where(flip_h, xb.flip(3), xb)
    flip_v = torch.rand(n, 1, 1, 1, device=DEVICE) < 0.5
    return torch.where(flip_v, xb.flip(2), xb)


def build_dataframes():
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    gt = pd.read_csv(GT_PATH)
    meta_derm = meta[meta["image_type"] == "dermoscopic"].copy()
    merged = meta_derm.merge(gt, on="lesion_id", how="inner")
    merged["target"] = merged[CLASSES].values.argmax(axis=1)

    splits_dir = ROOT / "splits"
    if (splits_dir / "train_split.csv").exists():
        train_s = pd.read_csv(splits_dir / "train_split.csv")
        val_s = pd.read_csv(splits_dir / "val_split.csv")
        key = "lesion_id" if "lesion_id" in train_s.columns else "isic_id"
        train_df = merged[merged[key].isin(train_s[key])].copy().reset_index(drop=True)
        val_df = merged[merged[key].isin(val_s[key])].copy().reset_index(drop=True)
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        tr_idx, va_idx = next(sgkf.split(merged, merged["target"], merged["lesion_id"]))
        train_df = merged.iloc[tr_idx].copy().reset_index(drop=True)
        val_df = merged.iloc[va_idx].copy().reset_index(drop=True)

    return train_df, val_df


def load_cached_tensors(df, name):
    """Pre-decodes images into a uint8 RAM tensor with safe disk fallback."""
    cache_path = CACHE_DIR / f"images_{name}_{len(df)}.pt"
    if cache_path.exists():
        try:
            print(f" Loading pre-cached {name} images from {cache_path.name}...")
            return torch.load(cache_path)
        except Exception:
            print(f" ⚠️ Cache file {cache_path.name} corrupted. Re-processing images...")
            cache_path.unlink(missing_ok=True)

    print(f" Pre-processing {len(df)} {name} images into RAM (one-time setup)...")
    img_index = {p.stem: p for p in IMG_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}

    t0 = time.time()
    X = torch.empty((len(df), 3, 224, 224), dtype=torch.uint8)
    for i, isic_id in enumerate(df["isic_id"]):
        fpath = img_index[isic_id]
        img = Image.open(fpath).convert("RGB").resize((224, 224))
        X[i] = torch.from_numpy(np.array(img)).permute(2, 0, 1)

    try:
        torch.save(X, cache_path)
        print(f" Cached {name} set to disk in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f" ℹ️ Notice: Disk cache save bypassed ({e}). Operating with RAM tensors.")

    return X


def tune_class_thresholds(val_probs, val_targets):
    best_thresholds = {}
    for c_idx, c_name in enumerate(CLASSES):
        best_f1, best_t = -1.0, 0.20
        y_true_c = (val_targets == c_idx).astype(int)
        for t in np.linspace(0.05, 0.50, 46):
            y_pred_c = (val_probs[:, c_idx] >= t).astype(int)
            score = f1_score(y_true_c, y_pred_c, zero_division=0)
            if score > best_f1:
                best_f1, best_t = score, t
        best_thresholds[c_name] = float(best_t)
    return best_thresholds


def main():
    print(f" Training device: {DEVICE}")
    train_df, val_df = build_dataframes()
    print(f"Train samples: {len(train_df)} | Val samples: {len(val_df)}")

    X_train = load_cached_tensors(train_df, "train")
    y_train = torch.tensor(train_df["target"].values, dtype=torch.long)

    X_val = load_cached_tensors(val_df, "val")
    y_val = torch.tensor(val_df["target"].values, dtype=torch.long)

    counts = torch.bincount(y_train, minlength=11).float()
    class_weights = (len(y_train) / (11.0 * torch.clamp(counts, min=1.0))).to(DEVICE)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(DEVICE)

    optimizer = optim.Adam([
        {"params": [p for n, p in model.named_parameters() if not n.startswith("fc")], "lr": 1e-5},
        {"params": model.fc.parameters(), "lr": 1e-3}
    ])
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    batch_size = 64
    epochs = 15
    best_val_f1 = -1.0
    best_val_probs, best_val_targets = None, None

    print("\n Starting fast training loop...")
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(X_train))
        total_loss = 0.0

        for i in range(0, len(X_train), batch_size):
            idx = order[i:i + batch_size]
            xb = augment(prep(X_train[idx]))
            yb = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        # Fast Validation
        model.eval()
        val_probs_list = []
        with torch.no_grad():
            for i in range(0, len(X_val), batch_size):
                xb = prep(X_val[i:i + batch_size])
                logits = model(xb)
                val_probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())

        val_probs_arr = np.vstack(val_probs_list)
        val_preds = val_probs_arr.argmax(axis=1)
        val_targets_arr = y_val.numpy()

        macro_f1 = f1_score(val_targets_arr, val_preds, average="macro", zero_division=0)
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {total_loss/len(X_train):.4f} | Val Macro-F1: {macro_f1:.4f} | ({elapsed:.1f}s/epoch)")

        if macro_f1 > best_val_f1:
            best_val_f1 = macro_f1
            best_val_probs = val_probs_arr
            best_val_targets = val_targets_arr
            torch.save(model.state_dict(), OUT_DIR / "model_11class.pt")

    print(f"\n🏆 Best Validation Macro-F1: {best_val_f1:.4f}")
    thresholds = tune_class_thresholds(best_val_probs, best_val_targets)
    with open(OUT_DIR / "class_thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    print(" Saved m5_final/class_thresholds.json")


if __name__ == "__main__":
    main()