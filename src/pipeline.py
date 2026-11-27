"""
MILK10k project - shared pipeline code (used by M4 and M5).

Everything that must be IDENTICAL between training, evaluation and the leaderboard
file lives here: image loading/resizing, ImageNet normalisation, models, training loop,
metrics, threshold calibration. (Session 10: avoid train / serve skew.)

Conventions
-----------
* One dermoscopic image per lesion, resized once to 224x224 (uint8), cached on disk.
* Splits = the lesion-level CSVs in splits/ (the same ones used since Session 5).
* 3-class target: diagnosis_1 -> CLASSES_3.   11-class target: training_gt.csv -> CLASSES_11.
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, recall_score

# --------------------------------------------------------------------------- constants
CLASSES_3 = ["Benign", "Indeterminate", "Malignant"]
# Order of training_gt.csv columns = order of the submission columns
CLASSES_11 = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
IMG_SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
HEAD_ATTR = {"resnet18": "fc", "vit_b_16": "heads", "efficientnet_b0": "classifier"}


# --------------------------------------------------------------------------- paths / env
def find_root() -> Path:
    """Walk up from this file (then from the cwd) until data/milk10k/metadata.csv is found."""
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for p in [start, *start.parents]:
            if (p / "data" / "milk10k" / "metadata.csv").is_file():
                return p
    return Path(__file__).resolve().parents[1]  # fallback: repo root


ROOT = find_root()
DATA_DIR = ROOT / "data" / "milk10k"
IMG_DIR = DATA_DIR / "images"
SPLITS_DIR = ROOT / "splits"
CACHE_DIR = ROOT / "outputs" / "cache"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_all(s: int = 0) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------- data tables
def _fallback_splits(derm: pd.DataFrame, seed: int = 0):
    """Same recipe as Sessions 5-6 (5-fold outer, 7-fold inner). Only used if splits/ is missing."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = derm["diagnosis_1"].astype("category").cat.codes.to_numpy()
    g = derm["lesion_id"].to_numpy()
    tv, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(derm)), y, g))
    tr_rel, va_rel = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(np.zeros(len(tv)), y[tv], g[tv]))
    return {"train": derm.iloc[tv[tr_rel]], "val": derm.iloc[tv[va_rel]], "test": derm.iloc[te]}


def load_tables() -> dict[str, pd.DataFrame]:
    """
    Returns {'train','val','test'} -> DataFrame with ONE dermoscopic row per lesion and columns:
    isic_id, lesion_id, diagnosis_1, y3 (0..2), dx11, y11 (0..10), sex, age_approx,
    anatom_site_general, skin_tone (str).
    """
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    gt = pd.read_csv(DATA_DIR / "supplements" / "training_gt.csv")
    gt_cols = [c for c in gt.columns if c != "lesion_id"]
    assert gt_cols == CLASSES_11, f"training_gt.csv column order changed: {gt_cols}"
    gt["dx11"] = gt[CLASSES_11].values.argmax(1)
    gt["dx11"] = gt["dx11"].map(dict(enumerate(CLASSES_11)))

    derm = meta[meta["image_type"] == "dermoscopic"].reset_index(drop=True)
    assert derm["lesion_id"].is_unique

    if all((SPLITS_DIR / f"{n}_split.csv").is_file() for n in ("train", "val", "test")):
        ids = {n: set(pd.read_csv(SPLITS_DIR / f"{n}_split.csv")["lesion_id"]) for n in ("train", "val", "test")}
        parts = {n: derm[derm["lesion_id"].isin(s)] for n, s in ids.items()}
        source = "splits/*.csv"
    else:
        parts, source = _fallback_splits(derm), "fallback StratifiedGroupKFold"
    print(f"[data] split source: {source}")

    # optional per-image info: skin tone class (supplements/training_input.csv)
    tone = None
    inp_path = DATA_DIR / "supplements" / "training_input.csv"
    if inp_path.is_file():
        inp = pd.read_csv(inp_path)
        col = next((c for c in inp.columns if "skin_tone" in c.lower()), None)
        if col is not None:
            tone = inp[["isic_id", col]].rename(columns={col: "skin_tone"})

    out = {}
    for n, d in parts.items():
        d = d.merge(gt[["lesion_id", "dx11"]], on="lesion_id", how="left", validate="1:1")
        assert d["dx11"].notna().all(), "lesion without 11-class label"
        if tone is not None:
            d = d.merge(tone, on="isic_id", how="left")
        else:
            d["skin_tone"] = np.nan
        d["skin_tone"] = d["skin_tone"].astype("object").where(d["skin_tone"].notna(), "unknown").astype(str)
        d["y3"] = d["diagnosis_1"].map({c: i for i, c in enumerate(CLASSES_3)})
        d["y11"] = d["dx11"].map({c: i for i, c in enumerate(CLASSES_11)})
        out[n] = d.reset_index(drop=True)

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert set(out[a].lesion_id).isdisjoint(out[b].lesion_id), f"LEAKAGE between {a} and {b}"
    print("[data] lesions:", {n: len(d) for n, d in out.items()}, "| no lesion shared between splits")
    return out


def labels(df: pd.DataFrame, target: int) -> np.ndarray:
    return df["y3" if target == 3 else "y11"].to_numpy().astype(int)


def class_names(target: int) -> list[str]:
    return CLASSES_3 if target == 3 else CLASSES_11


# --------------------------------------------------------------------------- images
def image_index(img_dir: Path = IMG_DIR) -> dict[str, Path]:
    return {p.stem: p for p in Path(img_dir).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def load_uint8(path) -> torch.Tensor:
    """THE image-loading function (training, validation, test, predict, submission): (3,224,224) uint8."""
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


def load_images(df: pd.DataFrame, split: str) -> torch.Tensor:
    """All images of a table as one uint8 tensor, decoded once and cached (cache checks the ids)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / f"images224_{split}.pt"
    ids = list(df["isic_id"])
    if f.exists():
        d = torch.load(f)
        if d["ids"] == ids:
            print(f"[images] {split}: loaded cache {tuple(d['X'].shape)}")
            return d["X"]
        print(f"[images] {split}: cache belongs to another split, rebuilding")
    t0, index = time.perf_counter(), image_index()
    X = torch.stack([load_uint8(index[i]) for i in ids])
    torch.save({"ids": ids, "X": X}, f)
    print(f"[images] {split}: decoded {tuple(X.shape)} in {time.perf_counter() - t0:.0f} s")
    return X


def prep(xb: torch.Tensor, device) -> torch.Tensor:
    """uint8 -> float [0,1] -> ImageNet normalisation. Same function at train and inference."""
    return (xb.to(device).float() / 255 - MEAN.to(device)) / STD.to(device)


def augment(xb: torch.Tensor) -> torch.Tensor:
    """Label-preserving: random 90-degree rotation + flips (no interpolation, no colour change)."""
    n = xb.size(0)
    k = torch.randint(0, 4, (n,), device=xb.device)
    out = torch.empty_like(xb)
    for r in range(4):
        m = k == r
        if m.any():
            out[m] = torch.rot90(xb[m], r, dims=(2, 3))
    flip = torch.rand(n, 1, 1, 1, device=xb.device) < 0.5
    return torch.where(flip, out.flip(3), out)


# --------------------------------------------------------------------------- models
def build_model(arch: str, n_classes: int, mode: str = "full", pretrained: bool = True) -> nn.Module:
    """ImageNet backbone + new head. In every mode the head is replaced, so checkpoints reload cleanly."""
    from torchvision import models as tvm

    if arch == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(512, n_classes)
    elif arch == "vit_b_16":
        m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.heads = nn.Linear(768, n_classes)
    elif arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        if mode == "frozen":
            m.classifier = nn.Linear(1280, n_classes)
        else:
            m.classifier[1] = nn.Linear(1280, n_classes)
    else:
        raise ValueError(arch)
    return m


def _params(x):
    return list(x.parameters()) if isinstance(x, nn.Module) else [x]


def param_groups(model: nn.Module, arch: str, mode: str, lr_scale: float = 1.0) -> list[dict]:
    """
    Freeze everything, then unfreeze what `mode` trains. Discriminative learning rates (Session 7):
    tiny for generic early layers, larger for the new head.
      full    : every layer      partial : last block(s) + head      frozen : head only
    """
    for p in model.parameters():
        p.requires_grad = False
    if arch == "resnet18":
        head = [model.fc]
        if mode == "full":
            spec = [([model.conv1, model.bn1, model.layer1, model.layer2], 1e-5), ([model.layer3], 3e-5),
                    ([model.layer4], 1e-4)]
        elif mode == "partial":
            spec = [([model.layer3], 3e-5), ([model.layer4], 1e-4)]
        else:
            spec = []
    elif arch == "vit_b_16":
        head, blocks = [model.heads], list(model.encoder.layers)
        if mode == "full":
            spec = [([model.conv_proj, model.class_token, model.encoder.pos_embedding, *blocks[:6]], 1e-5),
                    ([*blocks[6:], model.encoder.ln], 3e-5)]
        elif mode == "partial":
            spec = [([*blocks[-4:], model.encoder.ln], 3e-5)]
        else:
            spec = []
    else:  # efficientnet_b0
        head = [model.classifier]
        if mode == "full":
            spec = [([model.features], 1e-4)]
        elif mode == "partial":
            spec = [([model.features[5:]], 1e-4)]
        else:
            spec = []
    spec = spec + [(head, 1e-3)]
    groups = []
    for mods, lr in spec:
        ps = [p for mod in mods for p in _params(mod)]
        for p in ps:
            p.requires_grad = True
        groups.append({"params": ps, "lr": lr * lr_scale})
    return groups


def class_weights(y: np.ndarray, K: int, power: float = 1.0) -> torch.Tensor:
    """n / (K * n_c) as in Session 6 (power=1). power<1 softens extreme weights of very rare classes."""
    cnt = np.maximum(np.bincount(y, minlength=K), 1).astype(float)
    w = (len(y) / (K * cnt)) ** power
    return torch.tensor(w / (w * cnt / len(y)).sum(), dtype=torch.float32)  # keeps the mean weight ~1


def _freeze_bn_if_frozen(model: nn.Module) -> None:
    """BatchNorm layers whose weights are frozen must also keep their running statistics."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters(recurse=False)):
            m.eval()


@torch.no_grad()
def predict_proba(model: nn.Module, X: torch.Tensor, device, bs: int = 128, tta: bool = False) -> np.ndarray:
    """Softmax probabilities (n, K). tta=True averages the 4 flip variants."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = prep(X[i:i + bs], device)
        views = [xb] + ([xb.flip(3), xb.flip(2), xb.flip(2).flip(3)] if tta else [])
        out.append(torch.stack([F.softmax(model(v).float(), 1) for v in views]).mean(0).cpu())
    return torch.cat(out).numpy()


def macro_f1(y, pred, K=None, labels_=None) -> float:
    lab = labels_ if labels_ is not None else (list(range(K)) if K else None)
    return float(f1_score(y, pred, labels=lab, average="macro", zero_division=0))


def _state_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fit(model, groups, X_tr, y_tr, X_va, y_va, K, epochs, device, weights, batch_size=64, tag="", log=print):
    """Session 6/7 loop (+ one-cycle LR). Keeps the epoch with the best VALIDATION macro-F1."""
    model.to(device)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(X_tr) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.2)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    y_t = torch.as_tensor(y_tr)
    use_amp = device == "cuda"
    hist, best = [], {"f1": -1.0}
    for ep in range(epochs):
        model.train()
        _freeze_bn_if_frozen(model)
        t0, total = time.perf_counter(), 0.0
        order = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            idx = order[i:i + batch_size]
            if len(idx) < 2:
                continue
            xb, yb = augment(prep(X_tr[idx], device)), y_t[idx].to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        f1 = macro_f1(y_va, predict_proba(model, X_va, device).argmax(1), K)
        hist.append({"epoch": ep, "train_loss": total / len(X_tr), "val_f1": f1})
        log(f"[{tag}] epoch {ep} loss {total / len(X_tr):.3f} val macro-F1 {f1:.3f} ({time.perf_counter() - t0:.0f} s)")
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": ep, "state": _state_cpu(model)}
    model.load_state_dict(best["state"])
    return pd.DataFrame(hist).set_index("epoch"), best["epoch"]


@torch.no_grad()
def _embed(model, attr, X, device, bs=128):
    model.eval()
    return torch.cat([model(prep(X[i:i + bs], device)).cpu() for i in range(0, len(X), bs)])


def fit_frozen_head(model, arch, X_tr, y_tr, X_va, y_va, K, device, weights, epochs=40, lr=1e-3, log=print, tag=""):
    """Strategy 1 (Session 7/9): backbone frozen -> features computed ONCE -> train only a linear head."""
    attr = HEAD_ATTR[arch]
    head = getattr(model, attr)
    setattr(model, attr, nn.Identity())
    model.to(device)
    F_tr, F_va = _embed(model, attr, X_tr, device), _embed(model, attr, X_va, device)
    head.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    y_t, best = torch.as_tensor(y_tr), {"f1": -1.0}
    for ep in range(epochs):
        head.train()
        order = torch.randperm(len(F_tr))
        for i in range(0, len(F_tr), 64):
            idx = order[i:i + 64]
            opt.zero_grad()
            loss_fn(head(F_tr[idx].to(device)), y_t[idx].to(device)).backward()
            opt.step()
        with torch.no_grad():
            f1 = macro_f1(y_va, head(F_va.to(device)).argmax(1).cpu().numpy(), K)
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": ep, "state": copy.deepcopy(head.state_dict())}
    head.load_state_dict(best["state"])
    setattr(model, attr, head)
    log(f"[{tag}] frozen head: best epoch {best['epoch']} val macro-F1 {best['f1']:.3f}")
    return pd.DataFrame({"val_f1": [best["f1"]]}), best["epoch"]


def train_model(arch, mode, K, X_tr, y_tr, X_va, y_va, epochs, weights, device, seed=0, lr_scale=1.0, log=print):
    seed_all(seed)
    tag = f"{arch}:{mode}"
    model = build_model(arch, K, mode, pretrained=True)
    groups = param_groups(model, arch, mode, lr_scale)
    n_tr = sum(p.numel() for g in groups for p in g["params"])
    log(f"[{tag}] training {n_tr:,} of {sum(p.numel() for p in model.parameters()):,} parameters on {device}")
    if mode == "frozen":
        hist, best_ep = fit_frozen_head(model, arch, X_tr, y_tr, X_va, y_va, K, device, weights, log=log, tag=tag)
    else:
        hist, best_ep = fit(model, groups, X_tr, y_tr, X_va, y_va, K, epochs, device, weights, tag=tag, log=log)
    return model.to(device).eval(), hist, best_ep, n_tr


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, arch, mode, classes, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": _state_cpu(model), "arch": arch, "mode": mode, "classes": list(classes), **extra}, path)


def load_checkpoint(path, device=None):
    device = device or get_device()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["arch"], len(ck["classes"]), ck["mode"], pretrained=False)
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck


# --------------------------------------------------------------------------- metrics
def bootstrap_ci(y, pred, labels_=None, n=1000, seed=0):
    """95% bootstrap interval of macro-F1, resampling lesions."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        s.append(f1_score(y[i], pred[i], labels=labels_, average="macro", zero_division=0))
    return [float(v) for v in np.percentile(s, [2.5, 97.5])]


def recalls(y, pred, K):
    return [float(r) for r in recall_score(y, pred, labels=list(range(K)), average=None, zero_division=0)]


# --- official leaderboard metric: binarise each probability at 0.5, F1 per class, plain mean ---
def leaderboard_f1(y, probs, K=None) -> float:
    K = K or probs.shape[1]
    f = [f1_score(np.asarray(y) == c, probs[:, c] >= 0.5, zero_division=0) for c in range(K)]
    return float(np.mean(f))


def tune_thresholds(y, probs, grid=np.arange(0.05, 0.951, 0.025), min_pos=5) -> list[float]:
    """One threshold per class maximising that class's F1 on VALIDATION. Classes with < min_pos
    positives keep 0.5 (too few lesions to tune on). Ties go to the value closest to 0.5."""
    y = np.asarray(y)
    thr = np.full(probs.shape[1], 0.5)
    for c in range(probs.shape[1]):
        yt = y == c
        if yt.sum() < min_pos:
            continue
        sc = np.array([f1_score(yt, probs[:, c] >= t, zero_division=0) for t in grid])
        cand = grid[sc >= sc.max() - 1e-12]
        thr[c] = cand[np.argmin(np.abs(cand - 0.5))]
    return [float(t) for t in thr]


def calibrate(probs: np.ndarray, thr) -> np.ndarray:
    """Monotone rescale per class so that its tuned threshold sits at 0.5 (values stay in [0, 1])."""
    t = np.clip(np.asarray(thr, dtype=float), 0.01, 0.99)[None, :]
    p = np.clip(probs, 0, 1)
    return np.where(p <= t, 0.5 * p / t, 0.5 + 0.5 * (p - t) / (1 - t))


def load_json(path, default=None):
    path = Path(path)
    return json.load(open(path)) if path.exists() else (default if default is not None else {})


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=2)
