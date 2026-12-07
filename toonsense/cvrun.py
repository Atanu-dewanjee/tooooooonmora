"""Generic cross-validated comparison of candidate models (used by Stages 5-7).

A Candidate is a factory(n_classes=..., seed=..., **hp) -> model with fit(*Xs, y) / predict(*Xs)
(and predict_proba for late fusion), plus a small hyperparameter grid. Every candidate is
evaluated on the SAME dev-only CV folds as the encoder comparison (probe.cv_folds), with
hyperparameters chosen per task by mean CV macro-F1 (ties -> earliest grid entry, so grids are
ordered simplest/most-regularised first). The test split is never touched.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .data import assert_no_test
from .metrics import classification_metrics
from .probe import cv_folds


@dataclass
class Candidate:
    factory: Callable[..., Any]
    grid: list[dict] = field(default_factory=lambda: [{}])


def hp_key(hp: dict) -> str:
    return json.dumps(hp, sort_keys=True)


def fit_eval_multi(model, Xs: list[np.ndarray], y, tr, ev, n_classes: int) -> dict:
    t = time.perf_counter()
    model.fit(*[X[tr] for X in Xs], y[tr])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict(*[X[ev] for X in Xs])
    pred_s = time.perf_counter() - t
    return {**classification_metrics(y[ev], pred, n_classes), "fit_seconds": fit_s,
            "predict_ms_per_sample": 1000 * pred_s / max(len(ev), 1), "n_train": int(len(tr)), "n_eval": int(len(ev))}


def run_candidates_cv(cands: dict[str, Candidate], inputs, labels: dict, K: dict, df: pd.DataFrame, seeds,
                      tag_col: str = "candidate", log: bool = True) -> pd.DataFrame:
    """inputs: list of arrays shared by all candidates, or {candidate: list of arrays}."""
    folds = cv_folds(df, seeds)
    rows = []
    for cname, cand in cands.items():
        Xs = inputs[cname] if isinstance(inputs, dict) else inputs
        t0 = time.perf_counter()
        for task, y in labels.items():
            for gi, hp in enumerate(cand.grid):
                for s, k, tr, ev in folds:
                    model = cand.factory(n_classes=K[task], seed=s, **hp)
                    r = fit_eval_multi(model, Xs, y, tr, ev, K[task])
                    rows.append({tag_col: cname, "task": task, "hp": hp_key(hp), "hp_idx": gi, **hp,
                                 "seed": s, "fold": k, **r})
        if log:
            print(f"  [cv] {cname}: {time.perf_counter() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def select_hp(cv: pd.DataFrame, tag_col: str = "candidate") -> dict[tuple[str, str], str]:
    m = cv.groupby([tag_col, "task", "hp", "hp_idx"])["f1"].mean().reset_index()
    m = m.sort_values([tag_col, "task", "f1", "hp_idx"], ascending=[True, True, False, True])
    best = m.groupby([tag_col, "task"]).first()["hp"]
    return {k: v for k, v in best.items()}


def at_selected(cv: pd.DataFrame, sel: dict, tag_col: str = "candidate") -> pd.DataFrame:
    keep = [sel[(c, t)] == h for c, t, h in zip(cv[tag_col], cv["task"], cv["hp"])]
    return cv[np.asarray(keep, dtype=bool)]


def summarize(cv_sel: pd.DataFrame, tag_col: str = "candidate") -> pd.DataFrame:
    g = cv_sel.groupby([tag_col, "task"])
    out = g[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["fit_seconds_mean"] = g["fit_seconds"].mean()
    out["predict_ms_per_sample"] = g["predict_ms_per_sample"].mean()
    out["hp"] = g["hp"].first()
    out["n_runs"] = g.size()
    return out.reset_index()


def rank(cv_sel: pd.DataFrame, tag_col: str = "candidate") -> pd.DataFrame:
    """Per candidate: distribution over (seed, fold) of the task-averaged metrics -> mean +/- std."""
    per_run = cv_sel.groupby([tag_col, "seed", "fold"])[["accuracy", "precision", "recall", "f1"]].mean()
    g = per_run.groupby(tag_col)
    r = pd.DataFrame({
        "cv_f1_mean": g["f1"].mean(), "cv_f1_std": g["f1"].std(ddof=1),
        "cv_accuracy_mean": g["accuracy"].mean(), "cv_precision_mean": g["precision"].mean(),
        "cv_recall_mean": g["recall"].mean(),
        # cost per (seed, fold) run summed over the 5 tasks
        "train_seconds_per_run": cv_sel.groupby([tag_col, "seed", "fold"])["fit_seconds"].sum().groupby(tag_col).mean(),
        "predict_ms_per_sample": cv_sel.groupby(tag_col)["predict_ms_per_sample"].mean(),
    }).reset_index().sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)
    r.insert(0, "rank", np.arange(1, len(r) + 1))
    return r


def wide_table(summary: pd.DataFrame, ranking: pd.DataFrame, tag_col: str = "candidate") -> pd.DataFrame:
    cell = summary["f1_mean"].map("{:.3f}".format) + " ± " + summary["f1_std"].map("{:.3f}".format)
    w = summary.assign(cell=cell).pivot(index=tag_col, columns="task", values="cell").reindex(ranking[tag_col])
    w["overall (mean of tasks)"] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(ranking["cv_f1_mean"], ranking["cv_f1_std"])]
    return w


def run_holdout_candidates(cands: dict[str, Candidate], sel: dict, inputs, labels: dict, K: dict,
                           df: pd.DataFrame, seed: int, tag_col: str = "candidate"):
    """Fit on train, evaluate on val with the CV-selected hyperparameters. Returns (rows, models)."""
    sp = df["split"].to_numpy()
    tr, ev = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val")
    assert_no_test(df, tr)
    assert_no_test(df, ev)
    rows, models = [], {}
    for cname, cand in cands.items():
        Xs = inputs[cname] if isinstance(inputs, dict) else inputs
        for task, y in labels.items():
            hp = json.loads(sel[(cname, task)])
            model = cand.factory(n_classes=K[task], seed=seed, **hp)
            r = fit_eval_multi(model, Xs, y, tr, ev, K[task])
            rows.append({tag_col: cname, "task": task, "hp": hp_key(hp), **r})
            models[(cname, task)] = model
    return pd.DataFrame(rows), models
