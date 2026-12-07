"""The final selected model (Stage 7 config) as one object, refit on ALL dev rows (train + val).

FinalModel.fit uses only dev rows. Per task: Representation (fusion) -> classifier, exactly as in
Stage 7. predict_proba works on any (text features, image features), so perturbed inputs are
evaluated by the same model. torch_proba gives a differentiable path from encoder features to class
probabilities (used by Integrated Gradients / Grad-CAM) when the classifier allows it.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .classifiers import LateClassifier, ProbaClassifier
from .data import assert_no_test
from .fusion import Representation


class FinalTaskModel:
    def __init__(self, fusion_kind, fusion_hp, clf_name, clf_hp, n_classes, seed=42, neural_kw=None):
        self.fusion_kind, self.fusion_hp, self.clf_name, self.clf_hp = fusion_kind, fusion_hp, clf_name, clf_hp
        self.K, self.seed, self.neural_kw = n_classes, seed, neural_kw or {}

    def fit(self, Xt, Xv, y):
        self.rep = Representation(self.fusion_kind, self.fusion_hp, self.K, self.seed, self.neural_kw).fit(Xt, Xv, y)
        R = self.rep.transform(Xt, Xv)

        def make():
            return ProbaClassifier(self.clf_name, self.K, self.seed, neural_kw=self.neural_kw, **self.clf_hp)

        self.clf = LateClassifier(make) if self.fusion_kind == "late" else make()
        self.clf.fit(*R, y)
        return self

    def predict_proba(self, Xt, Xv) -> np.ndarray:
        return self.clf.predict_proba(*self.rep.transform(Xt, Xv))

    def predict(self, Xt, Xv) -> np.ndarray:
        return self.predict_proba(Xt, Xv).argmax(1)

    @property
    def differentiable(self) -> bool:
        return self.clf.differentiable

    def torch_proba(self, ft, fv):
        return self.clf.torch_proba(*self.rep.torch_transform(ft, fv))


class FinalModel:
    def __init__(self, config: dict, n_classes: dict, seed: int = 42, neural_kw: dict | None = None):
        self.config, self.K, self.seed, self.neural_kw = config, n_classes, seed, neural_kw or {}
        self.text_encoder, self.image_encoder = config["text_encoder"], config["image_encoder"]
        self.tasks: dict[str, FinalTaskModel] = {}

    def fit(self, Xt, Xv, labels: dict, df, rows: np.ndarray | None = None):
        """Fit every task on `rows` (default: all dev rows). Test rows are refused."""
        rows = np.flatnonzero(df["split"].to_numpy() != "test") if rows is None else rows
        assert_no_test(df, rows)
        c = self.config
        for task, y in labels.items():
            m = FinalTaskModel(c["fusion"], c["fusion_hyperparameters_per_task"].get(task, {}), c["classifier"],
                               c["classifier_hyperparameters_per_task"][task], self.K[task], self.seed, self.neural_kw)
            self.tasks[task] = m.fit(Xt[rows], Xv[rows], y[rows])
        self.n_train = int(len(rows))
        return self

    def fit_arrays(self, Xt, Xv, labels: dict):
        """Fit on explicit arrays (used by the augmentation experiment; caller guarantees dev-only rows)."""
        c = self.config
        for task, y in labels.items():
            m = FinalTaskModel(c["fusion"], c["fusion_hyperparameters_per_task"].get(task, {}), c["classifier"],
                               c["classifier_hyperparameters_per_task"][task], self.K[task], self.seed, self.neural_kw)
            self.tasks[task] = m.fit(Xt, Xv, y)
        self.n_train = int(len(Xt))
        return self

    def predict_proba(self, task, Xt, Xv):
        return self.tasks[task].predict_proba(Xt, Xv)

    def predict(self, task, Xt, Xv):
        return self.tasks[task].predict(Xt, Xv)

    @property
    def differentiable(self) -> bool:
        return all(m.differentiable for m in self.tasks.values())

    def save(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "FinalModel":
        return joblib.load(path)


def load_final_config(exp_dir: Path) -> dict:
    p = Path(exp_dir) / "06_final_model" / "final_model_config.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run Stage 7 first")
    return json.loads(p.read_text(encoding="utf-8"))
