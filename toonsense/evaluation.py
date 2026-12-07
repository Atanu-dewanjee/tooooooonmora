"""Stage 8a: one-time evaluation of the final model on the untouched test split.

Reported per task: Accuracy, macro Precision/Recall/F1 (+ 95% bootstrap CI), per-class
precision/recall/F1/support, confusion matrix, class distribution of the test split, and results
by language group. Text-only and image-only reference models (best Stage 3 encoder of each
modality, linear probe refit on dev) are also scored on test, as reference points only - they
play no role in any selection. CV results (Stages 3-7) and this held-out result are kept separate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from .data import assert_no_test
from .metrics import classification_metrics, confusion
from .probe import make_probe


def bootstrap_ci(y, pred, n_classes: int, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    f1s, accs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        m = classification_metrics(y[i], pred[i], n_classes)
        f1s.append(m["f1"])
        accs.append(m["accuracy"])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"f1_ci_low": float(np.percentile(f1s, lo)), "f1_ci_high": float(np.percentile(f1s, hi)),
            "accuracy_ci_low": float(np.percentile(accs, lo)), "accuracy_ci_high": float(np.percentile(accs, hi))}


def evaluate_predictions(name: str, preds: dict, probs: dict | None, labels: dict, K: dict, class_names: dict,
                         df_test: pd.DataFrame, n_boot: int = 1000, seed: int = 42):
    """preds/probs/labels: {task: array over test rows}. Returns dict of DataFrames + confusion matrices."""
    per_task, per_class, by_group, pred_rows, cms = [], [], [], [], {}
    groups = df_test["language_group"].to_numpy()
    for task, y in labels.items():
        p = preds[task]
        m = classification_metrics(y, p, K[task])
        per_task.append({"model": name, "task": task, **m, **bootstrap_ci(y, p, K[task], n_boot, seed),
                         "n_test": len(y), "majority_class_share": float(np.bincount(y, minlength=K[task]).max() / len(y))})
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(K[task])), zero_division=0)
        for c in range(K[task]):
            per_class.append({"model": name, "task": task, "class": class_names[task][c], "precision": pr[c],
                              "recall": rc[c], "f1": f1[c], "support": int(sup[c]),
                              "predicted_count": int((p == c).sum())})
        cms[task] = confusion(y, p, K[task])
        for g in sorted(set(groups)):
            sel = groups == g
            mg = classification_metrics(y[sel], p[sel], K[task])
            by_group.append({"model": name, "task": task, "language_group": g, "n": int(sel.sum()), **mg})
        for j, iid in enumerate(df_test["image_id"]):
            row = {"model": name, "task": task, "image_id": int(iid), "true": int(y[j]), "pred": int(p[j]),
                   "correct": bool(y[j] == p[j])}
            if probs is not None:
                row["confidence"] = float(probs[task][j].max())
                row["p_true"] = float(probs[task][j][y[j]])
            pred_rows.append(row)
    return {"per_task": pd.DataFrame(per_task), "per_class": pd.DataFrame(per_class),
            "by_language_group": pd.DataFrame(by_group), "predictions": pd.DataFrame(pred_rows), "confusion": cms}


def class_distribution(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for task, spec in cfg["tasks"].items():
        for split in ["train", "val", "test"]:
            vc = df.loc[df["split"] == split, spec["column"]].value_counts()
            for c in spec["classes"]:
                rows.append({"task": task, "class": c, "split": split, "count": int(vc.get(c, 0)),
                             "pct": round(100 * vc.get(c, 0) / max(vc.sum(), 1), 2)})
    return pd.DataFrame(rows)


def unimodal_reference(X, labels: dict, K: dict, df: pd.DataFrame, C_by_task: dict, seed: int):
    """Linear probe on one modality, refit on dev with the Stage 3 C; returns (preds, probs) on test."""
    sp = df["split"].to_numpy()
    dev, test = np.flatnonzero(sp != "test"), np.flatnonzero(sp == "test")
    assert_no_test(df, dev)
    preds, probs = {}, {}
    for task, y in labels.items():
        m = make_probe(C_by_task[task], seed).fit(X[dev], y[dev])
        pr = np.zeros((len(test), K[task]))
        pr[:, m.classes_] = m.predict_proba(X[test])
        probs[task], preds[task] = pr, pr.argmax(1)
    return preds, probs
