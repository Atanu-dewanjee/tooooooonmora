"""Reproducible multi-task stratified splits.

CMBan has five single-label tasks with very rare classes (e.g. 17 'Very Positive',
43 'Hateful Offensive'). Stratifying on one task can leave another task's rare class
absent from val/test, so we use iterative stratification (Sechidis et al., 2011) over
the concatenated one-hot encoding of all tasks plus language group and meme type.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def strat_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """One-hot encode each column and concatenate -> (n, K) 0/1 matrix."""
    return pd.get_dummies(df[columns].astype(str)).to_numpy(dtype=np.int64)


def iterative_stratification(Y: np.ndarray, ratios: list[float], seed: int) -> np.ndarray:
    """Assign each row to a subset index 0..len(ratios)-1. Rows of Y must be non-zero."""
    rng = np.random.default_rng(seed)
    n, _ = Y.shape
    ratios = np.asarray(ratios, dtype=float) / np.sum(ratios)
    want_label = np.outer(ratios, Y.sum(axis=0)).astype(float)  # (S, K)
    want_total = ratios * n
    assign = np.full(n, -1, dtype=int)
    remaining = np.ones(n, dtype=bool)
    while remaining.any():
        counts = Y[remaining].sum(axis=0)
        counts = np.where(counts > 0, counts, np.iinfo(np.int64).max)
        k = int(np.argmin(counts))  # rarest label among the unassigned rows
        rows = np.flatnonzero(remaining & (Y[:, k] == 1))
        rng.shuffle(rows)
        for r in rows:
            d = want_label[:, k]
            cand = np.flatnonzero(d == d.max())
            if len(cand) > 1:
                t = want_total[cand]
                cand = cand[t == t.max()]
            s = int(rng.choice(cand))
            assign[r] = s
            remaining[r] = False
            want_label[s] -= Y[r]
            want_total[s] -= 1
    return assign


def make_splits(df: pd.DataFrame, strat_cols: list[str], test_size: float, val_size: float,
                cv_folds: int, cv_seeds: list[int], seed: int) -> pd.DataFrame:
    """Return DataFrame[image_id, split, cv_fold_s{seed}...].

    - split: train / val / test (held-out test is created once and never used for selection)
    - cv_fold_s*: fold index 0..k-1 for train+val ('dev') rows, -1 for test rows.
      CV results and held-out test results are reported separately.
    """
    Y = strat_matrix(df, strat_cols)
    a = iterative_stratification(Y, [1 - test_size - val_size, val_size, test_size], seed)
    out = pd.DataFrame({"image_id": df["image_id"].to_numpy(), "split": np.array(["train", "val", "test"])[a]})
    dev = np.flatnonzero(out["split"] != "test")
    for s in cv_seeds:
        folds = np.full(len(df), -1, dtype=int)
        folds[dev] = iterative_stratification(Y[dev], [1.0] * cv_folds, s)
        out[f"cv_fold_s{s}"] = folds
    return out


def distribution_table(df: pd.DataFrame, split_col: str, columns: list[str]) -> pd.DataFrame:
    """Long table: column, class, split, count, pct (within split)."""
    rows = []
    for col in columns:
        ct = pd.crosstab(df[col], df[split_col])
        for cls in ct.index:
            for sp in ct.columns:
                n = int(ct.loc[cls, sp])
                rows.append({"column": col, "class": cls, "split": sp, "count": n,
                             "pct": round(100 * n / ct[sp].sum(), 2)})
    return pd.DataFrame(rows)
