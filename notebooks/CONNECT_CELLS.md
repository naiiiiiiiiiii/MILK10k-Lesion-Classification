# Connecting the session notebooks to the final project

Principle: **M1–M4 live in your session notebooks; the final notebook only collects them and does M5.**
The notebooks talk to the project through three small modules in `src/`:

| module | what it gives the notebooks |
|---|---|
| `src/pipeline.py` | the shared split (`P.load_tables()`), cached 224×224 images, models, training, metrics |
| `src/analysis.py` | M4 building blocks: model comparison, error analysis (Session 8 masks), fairness |
| `src/scoreboard.py` | `SB.collect()` merges every notebook's saved results into ONE scoreboard (same split, same metric) |

Which notebook feeds what:

| Notebook | Already saves | Needed change |
|---|---|---|
| `session_03_hw` (M1) | `splits/*.csv`, `label_map.json`, reports | none |
| `session_05_hw(v2)` (M2), `session_06_hw` (M3) | numbers on **other** splits | none in the notebooks; run `python m2_baseline/run_m2.py` once to re-score the forest and MLP on the shared split (the scoreboard needs this) |
| `session_07_hw` (M3) | `outputs/session_07_hw/results.json` | none (already on the shared split) |
| `session_08` | – | optional: its mask pipeline is reused in the error analysis (`analysis.lesion_stats`) |
| `session_09` (M4) | – | **Edits 1 and 2 below** |
| `session_10` (M5) | – | **Edit 3 below**: it calls the project's `predict()` and checks train/serve skew |

## Edit 1 · `session_09.ipynb`: use the shared split (replace the cell "0.2 Data: the same split as in previous sessions")

The Session 9 notebook builds its own 1,000-lesion / 599-lesion split, so its numbers are not comparable. Replace that cell with:

```python
import sys
sys.path.insert(0, str(Path.cwd().resolve().parent))      # notebooks/ -> repo root
from src import pipeline as P

tabs = P.load_tables()                                    # splits/*.csv from session_03_hw: 3742 / 749 / 749, leak-free
train_df, val_df = tabs["train"], tabs["val"]
CLASSES = P.CLASSES_3
X_all = {s: P.load_images(tabs[s], s) for s in tabs}      # decoded once, cached in outputs/cache/
X_train, X_val, X_test = X_all["train"], X_all["val"], X_all["test"]
y = {s: P.labels(tabs[s], 3) for s in tabs}
y_train, y_val, y_test = (torch.as_tensor(y[s]) for s in ("train", "val", "test"))
WORK_DIR = P.ROOT / "outputs"
print("training lesions:", len(train_df), "| validation lesions:", len(val_df))
```
Exercises 1–4 then run unchanged (set aside ~20–30 min for the ViT/ResNet features on 3,742 lesions).

## Edit 2 · `session_09.ipynb`: add Milestone 4 at the end (new cells)

```python
# ---- Milestone 4: best model, error analysis, fairness (same split, same metric) ----
from src import analysis as A, scoreboard as SB

results = A.compare_models(["resnet18:full", "vit_b_16:partial", "vit_b_16:frozen"],
                           tabs, X_all, y, target=3, epochs=8)   # trains, picks on VALIDATION, scores test once
best = A.finalize_m4(results, tabs, X_all, y, target=3, show=True)   # model_m4.pt, predictions, error analysis, fairness
SB.collect(show=True)                                              # updated scoreboard M2 -> M4
```
Then a Markdown cell with your written answers: *why this model won, what the misclassified images have in common, which groups are weaker (and which are too small to say)*.
This produces everything the brief asks for in M4: `m4_best_model/model_m4.pt`, `m4_test_predictions_3c.csv`, confusion matrix, misclassified images, fairness table, scoreboard.

## Optional · register any other result from any notebook

```python
from src import scoreboard as SB
SB.add_result("my extra model", val_f1=0.61, test_f1=0.58, milestone="M3", source="session_07_hw")
```

## Edit 3 · `session_10.ipynb`: use the project's `predict()` (M5)

Session 10 is about the correct inference transform and `predict()`. Add these cells so the notebook uses the same code as the leaderboard file.
(Needs `m5_final/train_11class.py` to have run once, so that `m5_final/model_11class.pt` exists.)

```python
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd().resolve().parent))          # notebooks/ -> repo root
from src import pipeline as P
from m5_final.predict import predict, _load

# 1) predict() on one new image: 11 probabilities, validation transform, model_11class.pt
tabs = P.load_tables()
row = tabs["val"].iloc[0]
path = P.image_index()[row["isic_id"]]
probs = predict(path)
print(row["dx11"], "->", max(probs, key=probs.get), {k: round(v, 3) for k, v in probs.items()})
```
```python
# 2) train/serve skew check: predict() from the FILE must equal the validation pipeline from the cached tensors
model, meta, device = _load(str(Path.cwd().resolve().parent / "m5_final/model_11class.pt"))
X_val = P.load_images(tabs["val"], "val")
p_cached = P.predict_proba(model, X_val[:1], device, tta=meta.get("use_tta", False))[0]
p_file = np.array([probs[c] for c in meta["classes"]])
print("max abs difference:", np.abs(p_cached - p_file).max())      # must be ~0 (same loader, same normalisation)
assert np.allclose(p_cached, p_file, atol=1e-5)
```
Optional multimodal demo (image + speech), only if your Session 10 notebook does it. Needs `pip install transformers` and `ffmpeg` (`brew install ffmpeg`):
```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
command = asr(str(Path.cwd().resolve().parent / "sample_command.wav"))["text"].lower()
print("heard:", command)
if any(w in command for w in ("classify", "predict", "diagnos", "lesion")):
    print(predict(path))              # the spoken command triggers the image model
```
The brief does not require an app or speech interface; this is only a demonstration of the same `predict()`.
