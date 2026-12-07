"""Metric definitions used consistently across all stages.

Precision / Recall / F1 are MACRO-averaged over ALL classes of the task (labels=range(K)),
so a class that is never predicted contributes 0 (zero_division=0). Accuracy is plain accuracy.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

METRICS = ["accuracy", "precision", "recall", "f1"]


def classification_metrics(y_true, y_pred, n_classes: int) -> dict[str, float]:
    labels = list(range(n_classes))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p), "recall": float(r), "f1": float(f)}


def per_class_f1(y_true, y_pred, n_classes: int) -> np.ndarray:
    _, _, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(n_classes)), average=None,
                                                 zero_division=0)
    return f


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
