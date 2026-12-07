"""Linear-probe evaluation of frozen features (identical protocol for every encoder).

Head: StandardScaler -> multinomial LogisticRegression(class_weight='balanced'), C from a small grid.
A linear probe is the standard way to compare frozen representations: it measures how linearly
accessible the task information is, with few hyperparameters and no seed sensitivity.

Protocols (test split is never touched; enforced by data.assert_no_test):
  cv       5-fold x 3 seeds on dev (= train + val). C chosen per task by mean CV macro-F1.
  holdout  fit on train, evaluate on val, using the C chosen above.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import assert_no_test, dev_mask
from .metrics import classification_metrics

DEFAULT_C_GRID = (0.01, 0.1, 1.0)


def make_probe(C: float, seed: int):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed))


def fit_eval(model, X, y, tr, ev, n_classes: int) -> dict:
    t = time.perf_counter()
    model.fit(X[tr], y[tr])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict(X[ev])
    pred_s = time.perf_counter() - t
    return {**classification_metrics(y[ev], pred, n_classes), "fit_seconds": fit_s,
            "predict_ms_per_sample": 1000 * pred_s / max(len(ev), 1), "n_train": int(len(tr)), "n_eval": int(len(ev))}


def cv_folds(df: pd.DataFrame, cv_seeds) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """[(seed, fold, train_idx, eval_idx)] over dev rows only."""
    dev = dev_mask(df)
    out = []
    for s in cv_seeds:
        f = df[f"cv_fold_s{s}"].to_numpy()
        for k in sorted(set(f[dev])):
            tr = np.flatnonzero(dev & (f != k))
            ev = np.flatnonzero(dev & (f == k))
            assert_no_test(df, tr)
            assert_no_test(df, ev)
            out.append((s, int(k), tr, ev))
    return out


def run_cv(X, labels: dict, n_classes: dict, df, cv_seeds, C_grid=DEFAULT_C_GRID, tag: str = "") -> pd.DataFrame:
    rows = []
    folds = cv_folds(df, cv_seeds)
    for task, y in labels.items():
        for C in C_grid:
            for s, k, tr, ev in folds:
                r = fit_eval(make_probe(C, s), X, y, tr, ev, n_classes[task])
                rows.append({"encoder": tag, "task": task, "C": C, "seed": s, "fold": k, **r})
    return pd.DataFrame(rows)


def run_baselines_cv(labels: dict, n_classes: dict, df, cv_seeds) -> pd.DataFrame:
    """Majority-class and stratified-random reference points under the same folds."""
    rows = []
    X = np.zeros((len(df), 1))
    for name, strat in [("baseline_majority", "most_frequent"), ("baseline_stratified_random", "stratified")]:
        for task, y in labels.items():
            for s, k, tr, ev in cv_folds(df, cv_seeds):
                r = fit_eval(DummyClassifier(strategy=strat, random_state=s), X, y, tr, ev, n_classes[task])
                rows.append({"encoder": name, "task": task, "C": np.nan, "seed": s, "fold": k, **r})
    return pd.DataFrame(rows)


def select_C(cv: pd.DataFrame) -> dict[str, float]:
    """Per task, C with the highest mean CV macro-F1 (ties -> smaller C, i.e. stronger regularisation)."""
    m = cv.groupby(["task", "C"])["f1"].mean().reset_index()
    m = m.sort_values(["task", "f1", "C"], ascending=[True, False, True])
    return m.groupby("task").first()["C"].to_dict()


def summarize_cv(cv: pd.DataFrame, chosen_C: dict | None) -> pd.DataFrame:
    """Mean/std over the CV runs at the chosen C per task."""
    if chosen_C is not None:
        cv = cv[cv.apply(lambda r: r["C"] == chosen_C[r["task"]], axis=1)]
    g = cv.groupby(["encoder", "task"])
    out = g[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["fit_seconds_mean"] = g["fit_seconds"].mean()
    out["n_runs"] = g.size()
    out = out.reset_index()
    out["C"] = out["task"].map(chosen_C) if chosen_C else np.nan
    return out


def run_mean_f1(cv: pd.DataFrame, chosen_C: dict | None) -> pd.Series:
    """Per (seed, fold) run, macro-F1 averaged over the tasks -> distribution for mean +/- std."""
    if chosen_C is not None:
        cv = cv[cv.apply(lambda r: r["C"] == chosen_C[r["task"]], axis=1)]
    return cv.groupby(["seed", "fold"])["f1"].mean()


def run_holdout(X, labels: dict, n_classes: dict, df, chosen_C: dict, seed: int, tag: str = ""):
    """Fit on train, evaluate on val. Returns (rows DataFrame, {task: fitted model})."""
    sp = df["split"].to_numpy()
    tr, ev = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val")
    assert_no_test(df, tr)
    assert_no_test(df, ev)
    rows, models = [], {}
    for task, y in labels.items():
        model = make_probe(chosen_C[task], seed)
        r = fit_eval(model, X, y, tr, ev, n_classes[task])
        rows.append({"encoder": tag, "task": task, "C": chosen_C[task], **r})
        models[task] = model
    return pd.DataFrame(rows), models
