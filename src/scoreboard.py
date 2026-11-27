"""
One scoreboard for the whole course, assembled from what each notebook produced (same split, same metric).

    from src import scoreboard as SB
    SB.collect(show=True)                         # reads every notebook's saved results, writes outputs/scoreboard_final.csv
    SB.add_result("my extra model", 0.61, 0.58, milestone="M3", source="session_07_hw")   # register anything else

Sources read automatically:
  m2_baseline/outputs/results_3c.json      majority, M2 tuned forest, M3 MLP     (m2_baseline/run_m2.py)
  outputs/session_07_hw/results.json       scratch CNN, ResNet-18 rows           (session_07_hw notebook)
  m4_best_model/outputs/results_3c.json    M4 ViT / ResNet comparison            (session_09 notebook, analysis.compare_models)
  outputs/scoreboard_manual.csv            rows added with add_result()
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import pipeline as P

R = P.ROOT
MANUAL = R / "outputs" / "scoreboard_manual.csv"
FINAL = R / "outputs" / "scoreboard_final.csv"
S7 = {"scratch_cnn": ("M3", "CNN from scratch"), "resnet18_frozen_head": ("M3", "ResNet-18 frozen + head"),
      "resnet18_layer4": ("M3", "ResNet-18 fine-tune layer4"), "resnet18_layer3_4": ("M3", "ResNet-18 fine-tune layer3+4"),
      "resnet18_full": ("M3", "ResNet-18 fine-tune ALL (Session 7)"), "efficientnet_b0_full": ("M3", "EfficientNet-B0 fine-tune ALL")}
M4_LABELS = {"resnet18:full": "ResNet-18 fine-tune ALL", "resnet18:partial": "ResNet-18 fine-tune layer3+4",
             "vit_b_16:partial": "ViT-B/16 fine-tune last 4 blocks", "vit_b_16:full": "ViT-B/16 fine-tune ALL",
             "vit_b_16:frozen": "ViT-B/16 frozen + head", "resnet18:frozen": "ResNet-18 frozen + head",
             "efficientnet_b0:full": "EfficientNet-B0 fine-tune ALL"}
COLS = ["Milestone", "Model", "Val F1", "Test F1", "CI low", "CI high", "Source"]


def add_result(model, val_f1, test_f1=None, milestone="", ci=(np.nan, np.nan), source="notebook"):
    """Register (or overwrite) one row. Use it in any notebook that produces a number on the shared split."""
    df = pd.read_csv(MANUAL) if MANUAL.exists() else pd.DataFrame(columns=COLS)
    df = df[df["Model"] != model]
    df.loc[len(df)] = [milestone, model, val_f1, test_f1, ci[0], ci[1], source]
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANUAL, index=False)


def _rows():
    rows = []
    m2 = P.load_json(R / "m2_baseline/outputs/results_3c.json")
    if m2:
        rows.append(("M2", "Majority class", m2["majority"]["val_f1"], m2["majority"]["test_f1"], np.nan, np.nan, "run_m2.py"))
        a = m2["m2"]
        rows.append(("M2", f"{a['label']} (tuned)", a["val_f1"], a["test_f1"], *a["test_ci"], "session_05 → run_m2.py"))
        b = m2["m3_mlp"]
        rows.append(("M3", f"{b['label']} (mean of {b['seeds']} seeds)", b["val_f1"], b["test_f1"], *b["test_ci_seed0"], "session_06 → run_m2.py"))
    s7 = P.load_json(R / "outputs/session_07_hw/results.json")
    for k, (ms, lab) in S7.items():
        if k in s7 and "test_f1" in s7[k]:
            ci = s7[k].get("test_ci", [np.nan, np.nan])
            rows.append((ms, lab, s7[k]["val_f1"], s7[k]["test_f1"], ci[0], ci[1], "session_07_hw"))
    m4 = P.load_json(R / "m4_best_model/outputs/results_3c.json")
    for n, r in m4.items():
        if isinstance(r, dict) and "spec" in r and "test_f1" in r:
            rows.append(("M4", M4_LABELS.get(r["spec"], r["spec"]) + " (M4 recipe)", r["val_f1"], r["test_f1"],
                         *r["test_ci"], "session_09 → analysis.compare_models"))
    if MANUAL.exists():
        man = pd.read_csv(MANUAL)
        rows = [r for r in rows if r[1] not in set(man["Model"])] + [tuple(x) for x in man[COLS].itertuples(index=False)]
    return rows


def collect(show=False) -> pd.DataFrame:
    df = pd.DataFrame(_rows(), columns=COLS)
    order = {"M2": 0, "M3": 1, "M4": 2}
    df = df.assign(_o=df["Milestone"].map(order).fillna(9)).sort_values(["_o"], kind="stable").drop(columns="_o").reset_index(drop=True)
    best = P.load_json(R / "m4_best_model/best_model.json")
    if best:
        df.loc[len(df)] = ["final", f"BEST → final: {best['arch']}:{best['mode']}", best["val_f1"], best["test_f1"], np.nan, np.nan, "best_model.json"]
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FINAL, index=False)
    if show and len(df):
        fig, ax = plt.subplots(figsize=(10, 0.5 * len(df) + 1.5))
        y, h = np.arange(len(df)), 0.38
        ax.barh(y - h / 2, df["Val F1"], h, label="validation", color="#F08200")
        xerr = np.vstack([np.nan_to_num(df["Test F1"] - df["CI low"]), np.nan_to_num(df["CI high"] - df["Test F1"])])
        ax.barh(y + h / 2, df["Test F1"], h, label="test (95% CI)", color="#4a6fa5", xerr=xerr, capsize=2)
        ax.set_yticks(y)
        ax.set_yticklabels(df["Milestone"] + " · " + df["Model"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("macro-F1 (3 classes, same split)")
        ax.legend(loc="lower right")
        plt.tight_layout()
        (R / "figures").mkdir(exist_ok=True)
        plt.savefig(R / "figures" / "scoreboard_final.png", dpi=150)
        plt.show()
    return df
