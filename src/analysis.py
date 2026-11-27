"""
M4 building blocks, callable from the Session 9 notebook (or from m4_best_model/run_m4.py):

    from src import analysis as A
    results = A.compare_models(["resnet18:full", "vit_b_16:partial", "vit_b_16:frozen"], tabs, X, y)   # train, choose on val, test once
    A.finalize_m4(results, tabs, X, y, show=True)    # model_m4.pt, predictions, error analysis, fairness

Everything is written to m4_best_model/outputs and m4_best_model/figures (read later by the scoreboard and the report).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from src import pipeline as P

M4_DIR = P.ROOT / "m4_best_model"
OUT, FIG = M4_DIR / "outputs", M4_DIR / "figures"


def _dirs():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)


def _finish(path, show):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close()


# ----------------------------------------------------------------------------- 1. compare models
def compare_models(specs, tabs, X, y, target=3, epochs=8, seed=0, retrain=False, device=None, log=print):
    """
    Train (or load) each 'arch:mode' on the TRAIN split, score VALIDATION, then score TEST once.
    Returns {name: {spec, val_f1, test_f1, test_ci, params_trained, ...}} for the given specs only.
    The caller / finalize_m4 picks the winner on validation, never on test.
    """
    _dirs()
    device = device or P.get_device()
    K = 3 if target == 3 else 11
    names = P.class_names(target)
    yy = {s: (v if isinstance(v, np.ndarray) else np.asarray(v)) for s, v in y.items()}
    w = P.class_weights(yy["train"], K)
    res_path = OUT / f"results_{K}c.json"
    allres = P.load_json(res_path)
    cur = []
    for spec in specs:
        arch, mode = spec.split(":")
        name = f"{arch}_{mode}_{K}c"
        cur.append(name)
        ck = OUT / f"{name}.pt"
        if ck.exists() and not retrain:
            model, _ = P.load_checkpoint(ck, device)
            log(f"[{spec}] loaded {ck.name}")
        else:
            model, hist, best_ep, n_tr = P.train_model(arch, mode, K, X["train"], yy["train"], X["val"], yy["val"],
                                                       epochs, w, device, seed, log=log)
            P.save_checkpoint(ck, model, arch, mode, names, best_epoch=int(best_ep))
            hist.to_csv(OUT / f"{name}_history.csv")
            allres[name] = dict(best_epoch=int(best_ep), params_trained=int(n_tr))  # fresh model: drop stale test scores
        pv = P.predict_proba(model, X["val"], device)
        allres.setdefault(name, {}).update(spec=spec, name=name, val_f1=P.macro_f1(yy["val"], pv.argmax(1), K),
                                           val_recall=P.recalls(yy["val"], pv.argmax(1), K))
        P.save_json(res_path, allres)
        log(f"[{spec}] validation macro-F1 = {allres[name]['val_f1']:.3f}")
        del model
    best = max(cur, key=lambda n: allres[n]["val_f1"])
    log(f"\nBEST (selected on validation): {allres[best]['spec']}  val macro-F1 {allres[best]['val_f1']:.3f}")
    for name in cur:  # test split: once per model, never used to choose
        r = allres[name]
        if "test_f1" in r:
            continue
        model, _ = P.load_checkpoint(OUT / f"{name}.pt", device)
        pt = P.predict_proba(model, X["test"], device)
        np.save(OUT / f"{name}_test_probs.npy", pt)
        pred = pt.argmax(1)
        r.update(test_f1=P.macro_f1(yy["test"], pred, K), test_recall=P.recalls(yy["test"], pred, K),
                 test_ci=P.bootstrap_ci(yy["test"], pred, labels_=list(range(K))))
        P.save_json(res_path, allres)
        log(f"[{r['spec']}] TEST macro-F1 {r['test_f1']:.3f} (95% CI {r['test_ci'][0]:.3f}-{r['test_ci'][1]:.3f})")
        del model
    return {n: allres[n] for n in cur}


# ----------------------------------------------------------------------------- 2. error analysis (uses Session 8 masks)
def lesion_stats(X):
    """Session 8 pipeline on the cached 224x224 images: lesion area, asymmetry, mean saturation, mean darkness."""
    rows = []
    for x in X.permute(0, 2, 3, 1).numpy().astype(float):
        gray = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        dark = ndimage.gaussian_filter(255 - gray, 2)
        hist, edges = np.histogram(dark, bins=256)
        c = (edges[:-1] + edges[1:]) / 2
        w0 = np.cumsum(hist)
        w1 = w0[-1] - w0
        m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
        m1 = ((hist * c).sum() - np.cumsum(hist * c)) / np.maximum(w1, 1)
        t = c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]  # Otsu
        m = ndimage.binary_opening(ndimage.binary_closing(dark > t, np.ones((5, 5))), np.ones((3, 3)))
        m = ndimage.binary_fill_holes(m)
        lab, n = ndimage.label(m)
        if n:
            m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
        asym = np.nan
        if m.any():
            ys, xs = np.where(m)
            crop = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            fl = np.fliplr(crop)
            asym = 1 - 2 * np.logical_and(crop, fl).sum() / max(crop.sum() + fl.sum(), 1)
        mx, mn = x.max(2), x.min(2)
        rows.append({"lesion_area": m.mean(), "asymmetry": asym,
                     "saturation": float(((mx - mn) / np.maximum(mx, 1)).mean()), "darkness": float((255 - gray).mean())})
    return pd.DataFrame(rows)


def error_analysis(df_test, X_test, y_test, probs, target=3, show=False):
    """Confusion matrix, classification report, error table with lesion-mask stats, 10 most important misclassified images."""
    _dirs()
    names, K = P.class_names(target), (3 if target == 3 else 11)
    tag = f"{K}c"
    y_test, pred = np.asarray(y_test), probs.argmax(1)
    cm = confusion_matrix(y_test, pred, labels=list(range(K)))
    fig, axes = plt.subplots(1, 2, figsize=(7 + 0.5 * K, 3.6 + 0.3 * K))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=axes[0], cmap="Oranges", colorbar=False, xticks_rotation=45)
    ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True).clip(1), display_labels=names).plot(
        ax=axes[1], cmap="Oranges", colorbar=False, values_format=".2f", xticks_rotation=45)
    axes[0].set_title("test: counts")
    axes[1].set_title("test: row-normalised (= recall)")
    _finish(FIG / f"confusion_matrix_test_{tag}.png", show)
    report = classification_report(y_test, pred, labels=list(range(K)), target_names=names, digits=3, zero_division=0)
    (OUT / f"classification_report_{tag}.txt").write_text(report)
    print(report)

    te = df_test.reset_index(drop=True)
    stats = lesion_stats(X_test)
    ana = pd.concat([te[["lesion_id", "isic_id", "sex", "age_approx", "anatom_site_general", "skin_tone"]], stats], axis=1)
    ana["true"], ana["pred"] = [names[i] for i in y_test], [names[i] for i in pred]
    ana["confidence"], ana["correct"] = probs.max(1), pred == y_test
    ana.to_csv(OUT / f"test_error_table_{tag}.csv", index=False)
    cmp_ = ana.groupby("correct")[["lesion_area", "asymmetry", "saturation", "darkness", "confidence"]].mean().round(3)
    cmp_.to_csv(OUT / f"errors_vs_correct_stats_{tag}.csv")
    print("lesion-mask statistics, correct vs wrong predictions:\n", cmp_)
    print("\nerror rate by anatomical site:\n", (1 - ana.groupby("anatom_site_general", dropna=False)["correct"].mean()).round(2).to_string())

    wrong = ana[~ana["correct"]].copy()
    wrong["dangerous"] = (wrong["true"] == "Malignant") if K == 3 else wrong["true"].isin(["BCC", "MEL", "SCCKA", "MAL_OTH", "AKIEC"])
    wrong = wrong.sort_values(["dangerous", "confidence"], ascending=False).head(10)
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax, (idx, r) in zip(axes.ravel(), wrong.iterrows()):
        ax.imshow(X_test[idx].permute(1, 2, 0).numpy())
        ax.set_title(f"true {r['true']}\npred {r['pred']} (p={r['confidence']:.2f})", fontsize=9,
                     color="crimson" if r["dangerous"] else "black")
        ax.axis("off")
    for ax in axes.ravel()[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Misclassified test lesions (red = a malignant lesion that was missed)")
    _finish(FIG / f"misclassified_{tag}.png", show)
    wrong.drop(columns=["dangerous"]).to_csv(OUT / f"misclassified_top10_{tag}.csv", index=False)
    return ana


# ----------------------------------------------------------------------------- 3. fairness
def fairness_table(df, y, pred, K, names, group_cols):
    rows = []
    mal = names.index("Malignant") if "Malignant" in names else None
    df = df.assign(_y=np.asarray(y), _p=np.asarray(pred))
    df["age_group"] = pd.cut(df["age_approx"], [0, 49, 69, 120], labels=["<50", "50-69", "70+"]).astype(object).fillna("unknown")
    for col in group_cols:
        for g, d in df.groupby(col):
            present = sorted(set(d["_y"]))
            f1 = P.macro_f1(d["_y"], d["_p"], labels_=present)
            ci = P.bootstrap_ci(d["_y"].to_numpy(), d["_p"].to_numpy(), labels_=present, n=500) if len(d) >= 10 else [np.nan, np.nan]
            row = {"attribute": col, "group": g, "n": len(d), "classes_present": len(present), "macro_F1": f1,
                   "CI_low": ci[0], "CI_high": ci[1], "small_group": len(d) < 50 or len(present) < K}
            if mal is not None and (d["_y"] == mal).any():
                row["recall_Malignant"] = float(((d["_p"] == mal) & (d["_y"] == mal)).sum() / (d["_y"] == mal).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def fairness_report(df_test, y_test, probs, overall_f1=None, target=3, show=False):
    _dirs()
    names, K = P.class_names(target), (3 if target == 3 else 11)
    pred = probs.argmax(1)
    fair = fairness_table(df_test.reset_index(drop=True), y_test, pred, K, names, ["sex", "skin_tone", "age_group"])
    fair.to_csv(OUT / f"fairness_{K}c.csv", index=False)
    print("FAIRNESS (macro-F1 on the test split; small_group=True -> read with care):\n", fair.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(fair) + 1.2))
    lab = fair["attribute"] + " = " + fair["group"].astype(str) + "  (n=" + fair["n"].astype(str) + ")"
    ax.barh(lab, fair["macro_F1"], color=["#bbbbbb" if s else "#F08200" for s in fair["small_group"]],
            xerr=[(fair["macro_F1"] - fair["CI_low"]).fillna(0), (fair["CI_high"] - fair["macro_F1"]).fillna(0)], capsize=2)
    if overall_f1 is not None:
        ax.axvline(overall_f1, color="k", ls="--", lw=1, label="overall")
        ax.legend()
    ax.invert_yaxis()
    ax.set_xlabel("test macro-F1 (grey = small group)")
    _finish(FIG / f"fairness_{K}c.png", show)
    return fair


# ----------------------------------------------------------------------------- 4. finalize M4
def finalize_m4(results, tabs, X, y, target=3, show=False):
    """Choose the winner on VALIDATION, save model_m4.pt + its test predictions, run error analysis and fairness."""
    _dirs()
    K, names = (3 if target == 3 else 11), P.class_names(target)
    best_name = max(results, key=lambda n: results[n]["val_f1"])
    b = results[best_name]
    shutil.copy(OUT / f"{best_name}.pt", M4_DIR / "model_m4.pt")
    pt = np.load(OUT / f"{best_name}_test_probs.npy")
    te = tabs["test"].reset_index(drop=True)
    out = te[["lesion_id", "isic_id"]].copy()
    out["true"] = [names[i] for i in np.asarray(y["test"])]
    out["pred"] = [names[i] for i in pt.argmax(1)]
    for j, c in enumerate(names):
        out[f"p_{c}"] = pt[:, j]
    out.to_csv(M4_DIR / f"m4_test_predictions_{K}c.csv", index=False)
    arch, mode = b["spec"].split(":")
    P.save_json(M4_DIR / "best_model.json", {"best": best_name, "arch": arch, "mode": mode, "target": K,
                                             "val_f1": b["val_f1"], "test_f1": b["test_f1"]})
    print(f"M4 winner: {b['spec']} | val {b['val_f1']:.3f} | test {b['test_f1']:.3f} -> m4_best_model/model_m4.pt")
    error_analysis(te, X["test"], y["test"], pt, target, show)
    fairness_report(te, y["test"], pt, b["test_f1"], target, show)
    return best_name
