"""Stage 8e: Romanization augmentation as an error-mitigation experiment (training data only).

For every DEV (train+val) meme whose OCR text contains Bangla script, a fully Romanized copy is
created with the rule-based transliterator (random spelling variants, own random stream - keyed
differently from the test perturbations) and encoded with the final text encoder. The final model
configuration (same hyperparameters, no re-tuning) is retrained on original + Romanized copies
(image features and labels duplicated) and compared with the original final model on the unchanged
test set and on the perturbed test copies. Test texts are never used for augmentation.

Caveat (reported): augmentation and the test 'transliteration' perturbation share one transliteration
scheme, so gains on that perturbation are an optimistic upper bound; the other perturbation types
give a less biased view.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .perturb_text import has_bangla, rng_for, transliterate


def romanized_copies(df_dev: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rows = []
    for iid, t in zip(df_dev["image_id"], df_dev["text"]):
        if t and has_bangla(t):
            rows.append({"image_id": int(iid), "text_orig": t,
                         "text_aug": transliterate(t, 1.0, rng_for("romanization-augmentation", seed, iid))})
    return pd.DataFrame(rows)


def augmented_training_arrays(Xt, Xv, labels: dict, df: pd.DataFrame, aug: pd.DataFrame, Xt_aug: np.ndarray):
    """Stack dev rows + augmented copies. Returns (Xt_train, Xv_train, labels_train, n_orig, n_aug)."""
    sp = df["split"].to_numpy()
    dev = np.flatnonzero(sp != "test")
    pos = {int(i): k for k, i in enumerate(df["image_id"])}
    aug_rows = np.array([pos[i] for i in aug["image_id"]], dtype=int)
    if (sp[aug_rows] == "test").any():
        raise AssertionError("Leakage guard: augmentation built from test memes")
    Xt_tr = np.vstack([Xt[dev], Xt_aug])
    Xv_tr = np.vstack([Xv[dev], Xv[aug_rows]])
    y_tr = {t: np.concatenate([y[dev], y[aug_rows]]) for t, y in labels.items()}
    return Xt_tr, Xv_tr, y_tr, len(dev), len(aug_rows)


def compare_models(long_orig: pd.DataFrame, long_aug: pd.DataFrame) -> pd.DataFrame:
    key = ["task", "condition", "text_perturbation", "image_perturbation", "severity"]
    a = long_orig[key + ["accuracy", "f1", "flip_rate"]]
    b = long_aug[key + ["accuracy", "f1", "flip_rate"]]
    m = a.merge(b, on=key, suffixes=("_original_model", "_augmented_model"))
    m["delta_f1"] = m["f1_augmented_model"] - m["f1_original_model"]
    m["delta_accuracy"] = m["accuracy_augmented_model"] - m["accuracy_original_model"]
    return m
