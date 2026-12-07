"""Stage 7: classifiers on the selected multimodal representation.

Representation (from the Stage 6 winner), built from TRAINING rows only in every fold:
  concat_lr / concat_mlp -> standardised [x_t ; x_v]        (the fusion operation is concatenation)
  gmu / bilinear         -> learned fused vector h from a fusion network trained on the training rows
                            (with the Stage 6-selected hyperparameters for that task)
  late                   -> no joint vector: each classifier is fitted per modality and the two
                            class-probability vectors are averaged (late fusion with that classifier)
The representation is computed once per (task, fold) and shared by all classifiers.

Classifiers (all class-imbalance aware): logreg, svm (RBF), rf, xgboost, mlp.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .cvrun import hp_key
from .data import assert_no_test
from .fusion import (NotDifferentiable, Representation, balanced_weights, masked_softmax, masked_softmax_t,
                     torch_scale, train_torch_net)
from .metrics import classification_metrics
from .probe import cv_folds

CLASSIFIERS = ("logreg", "svm", "rf", "xgboost", "mlp")


class ProbaClassifier:
    """Uniform wrapper: fit(X, y); predict_proba(X) -> (n, K) over ALL classes; predict(X)."""

    def __init__(self, name: str, n_classes: int, seed: int, n_jobs: int = 4, neural_kw: dict | None = None, **hp):
        if name not in CLASSIFIERS:
            raise ValueError(f"unknown classifier {name}")
        self.name, self.K, self.seed, self.hp, self.n_jobs = name, n_classes, seed, hp, n_jobs
        self.neural_kw = neural_kw or {}

    def fit(self, X, y):
        y = np.asarray(y)
        self.present = np.unique(y)
        if self.name == "logreg":
            self.m = make_pipeline(StandardScaler(), LogisticRegression(
                C=self.hp.get("C", 0.1), class_weight="balanced", max_iter=3000, random_state=self.seed)).fit(X, y)
        elif self.name == "svm":
            # SVC(probability=True) is deprecated (sklearn 1.9); recommended replacement: Platt scaling via
            # CalibratedClassifierCV(ensemble=False). Predictions = argmax of calibrated probabilities.
            svc = SVC(C=self.hp.get("C", 1.0), kernel="rbf", gamma="scale", class_weight="balanced",
                      random_state=self.seed)
            self.m = make_pipeline(StandardScaler(), CalibratedClassifierCV(
                svc, method="sigmoid", cv=3, ensemble=False)).fit(X, y)
        elif self.name == "rf":
            self.m = RandomForestClassifier(
                n_estimators=self.hp.get("n_estimators", 500), min_samples_leaf=self.hp.get("min_samples_leaf", 1),
                max_features="sqrt", class_weight="balanced_subsample", n_jobs=self.n_jobs,
                random_state=self.seed).fit(X, y)
        elif self.name == "xgboost":
            from xgboost import XGBClassifier

            # XGBoost needs contiguous labels 0..m-1: remap present classes, map back in predict_proba
            self.remap = {c: i for i, c in enumerate(self.present)}
            yy = np.array([self.remap[c] for c in y])
            sw = balanced_weights(y, self.K)[y]
            self.m = XGBClassifier(
                n_estimators=self.hp.get("n_estimators", 300), max_depth=self.hp.get("max_depth", 3),
                learning_rate=self.hp.get("learning_rate", 0.05), subsample=0.8, colsample_bytree=0.5,
                tree_method="hist", n_jobs=self.n_jobs, random_state=self.seed, verbosity=0).fit(X, yy, sample_weight=sw)
        else:  # mlp
            self.sc = StandardScaler().fit(X)
            kw = {**self.neural_kw, **self.hp}
            self.m, self.info = train_torch_net("mlp", [self.sc.transform(X)], y, self.K, self.seed, **kw)
        return self

    def predict_proba(self, X) -> np.ndarray:
        out = np.zeros((len(X), self.K))
        if self.name == "mlp":
            import torch

            with torch.no_grad():
                return masked_softmax(self.m(torch.tensor(self.sc.transform(X), dtype=torch.float32)), self.present)
        p = self.m.predict_proba(X)
        if self.name == "xgboost":
            if p.ndim == 1:  # binary edge case
                p = np.stack([1 - p, p], 1)
            out[:, self.present] = p
        else:
            classes = self.m.classes_ if hasattr(self.m, "classes_") else self.m[-1].classes_
            out[:, classes] = p
        return out

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(1)

    @property
    def differentiable(self) -> bool:
        return self.name in ("logreg", "mlp")

    def torch_proba(self, R):
        """Differentiable class probabilities (n, K) - exact equivalent of predict_proba for logreg/mlp."""
        import torch

        if self.name == "mlp":
            return masked_softmax_t(self.m(torch_scale(R, self.sc)), self.present)
        if self.name != "logreg":
            raise NotDifferentiable(f"{self.name} has no gradient path")
        sc, lr = self.m[0], self.m[-1]
        z = torch_scale(R, sc)
        logits = z @ torch.as_tensor(lr.coef_.T, dtype=z.dtype) + torch.as_tensor(lr.intercept_, dtype=z.dtype)
        if logits.shape[1] == 1:  # binary LR: one logit for classes_[1]
            logits = torch.cat([torch.zeros_like(logits), logits], dim=1)
        full = torch.full((R.shape[0], self.K), float("-inf"), dtype=z.dtype)
        full[:, torch.as_tensor(lr.classes_, dtype=torch.long)] = logits
        return torch.softmax(full, -1)


class LateClassifier:
    """Late fusion with an arbitrary classifier: one model per modality, probabilities averaged."""

    def __init__(self, make):
        self.make = make

    def fit(self, Xt, Xv, y):
        self.mt, self.mv = self.make().fit(Xt, y), self.make().fit(Xv, y)
        return self

    def predict_proba(self, Xt, Xv):
        return 0.5 * self.mt.predict_proba(Xt) + 0.5 * self.mv.predict_proba(Xv)

    def predict(self, Xt, Xv):
        return self.predict_proba(Xt, Xv).argmax(1)

    @property
    def differentiable(self) -> bool:
        return self.mt.differentiable

    def torch_proba(self, Rt, Rv):
        return 0.5 * self.mt.torch_proba(Rt) + 0.5 * self.mv.torch_proba(Rv)


def build_representation(fusion_kind: str, fusion_hp: dict, Xt, Xv, y, tr, ev, n_classes: int, seed: int,
                         neural_kw: dict | None = None) -> tuple[list, list]:
    """Return (inputs_tr, inputs_ev): lists of arrays, fitted on rows `tr` only."""
    rep = Representation(fusion_kind, fusion_hp, n_classes, seed, neural_kw).fit(Xt[tr], Xv[tr], y[tr])
    return rep.transform(Xt[tr], Xv[tr]), rep.transform(Xt[ev], Xv[ev])


def run_classifier_eval(fusion_kind: str, fusion_hp_by_task: dict, Xt, Xv, labels: dict, K: dict, df: pd.DataFrame,
                        splits: list, clf_grids: dict, neural_kw: dict | None = None, log: bool = True) -> pd.DataFrame:
    """splits: [(seed, fold, tr, ev)] (CV) or [(seed, 'holdout', tr, ev)]. Returns one row per fit."""
    rows = []
    for task, y in labels.items():
        t_task = time.perf_counter()
        for s, k, tr, ev in splits:
            assert_no_test(df, tr)
            assert_no_test(df, ev)
            t = time.perf_counter()
            in_tr, in_ev = build_representation(fusion_kind, fusion_hp_by_task.get(task, {}), Xt, Xv, y, tr, ev,
                                                K[task], s, neural_kw)
            rep_s = time.perf_counter() - t
            for clf, grid in clf_grids.items():
                for gi, hp in enumerate(grid):
                    def make(clf=clf, hp=hp):
                        return ProbaClassifier(clf, K[task], s, neural_kw=neural_kw, **hp)
                    model = LateClassifier(make) if fusion_kind == "late" else make()
                    t = time.perf_counter()
                    model.fit(*in_tr, y[tr])
                    fit_s = time.perf_counter() - t
                    t = time.perf_counter()
                    pred = model.predict(*in_ev)
                    pred_s = time.perf_counter() - t
                    rows.append({"classifier": clf, "task": task, "hp": hp_key(hp), "hp_idx": gi, **hp, "seed": s,
                                 "fold": k, **classification_metrics(y[ev], pred, K[task]), "fit_seconds": fit_s,
                                 "predict_ms_per_sample": 1000 * pred_s / len(ev), "representation_seconds": rep_s,
                                 "n_train": len(tr), "n_eval": len(ev)})
        if log:
            print(f"  [classifiers] {task}: {time.perf_counter() - t_task:.0f}s", flush=True)
    return pd.DataFrame(rows)


def cv_splits(df, seeds):
    return cv_folds(df, seeds)


def holdout_split(df, seed):
    sp = df["split"].to_numpy()
    return [(seed, "holdout", np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val"))]


def parse_hp_by_task(sel: dict, candidate: str) -> dict:
    """{(candidate, task): hp_json} -> {task: hp dict} for one candidate."""
    return {t: json.loads(h) for (c, t), h in sel.items() if c == candidate}
