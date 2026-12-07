"""Stage 8d: categorise the final model's test errors and test for associations.

Primary category per wrong (meme, task) prediction - transparent HEURISTIC rules, in priority order,
using the text-only (T) and image-only (V) reference models scored on the same test memes:
  ocr_related          meme is annotated as containing language, but OCR found no text or mean OCR
                       confidence < ocr_low
  cross_modal          T correct AND V correct, yet the fused model is wrong (integration failure)
  linguistic           V correct, T wrong   (the text evidence pulled the fused prediction off)
  visual               T correct, V wrong   (the visual evidence pulled the fused prediction off)
  contextual_cultural  T wrong AND V wrong  (neither modality alone suffices; likely needs context /
                       cultural knowledge - or the label is ambiguous)
These are proxies, not ground truth: a stratified sample is exported for manual verification.

Association tests (chi-square of error vs. attribute) for language group, OCR script, meme type
(cartoon/photo), text presence, OCR confidence bin, text-area bin and image-size bin.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

CATEGORIES = ["ocr_related", "cross_modal", "linguistic", "visual", "contextual_cultural"]


def text_area_fraction(boxes, w, h) -> float:
    if not boxes or not w or not h:
        return 0.0
    m = np.zeros((int(h), int(w)), dtype=bool)
    for b in boxes:
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        m[max(0, int(min(ys))):int(np.ceil(max(ys))), max(0, int(min(xs))):int(np.ceil(max(xs)))] = True
    return float(m.mean())


def build_error_table(pred: pd.DataFrame, pred_text: pd.DataFrame, pred_image: pd.DataFrame, df_test: pd.DataFrame,
                      text_boxes: dict, ocr_low: float = 0.35) -> pd.DataFrame:
    """One row per (meme, task) with correctness of final/T/V, attributes, and (for errors) a category."""
    key = ["image_id", "task"]
    t = pred_text[key + ["correct"]].rename(columns={"correct": "text_only_correct"})
    v = pred_image[key + ["correct"]].rename(columns={"correct": "image_only_correct"})
    m = pred.merge(t, on=key).merge(v, on=key)
    attrs = df_test[["image_id", "language_group", "language_tag", "Type", "ocr_script", "has_text", "ocr_mean_conf",
                     "text", "width", "height"]].copy()
    attrs["text_area_frac"] = [text_area_fraction(text_boxes.get(str(i)), w, h)
                               for i, w, h in zip(attrs["image_id"], attrs["width"], attrs["height"])]
    m = m.merge(attrs, on="image_id", how="left")
    has_text = m["has_text"].fillna(False).astype(bool)
    ocr_flag = (m["language_group"] != "Unspecified") & (~has_text | (m["ocr_mean_conf"].fillna(0) < ocr_low))
    T, V = m["text_only_correct"].astype(bool), m["image_only_correct"].astype(bool)
    cat = np.select([ocr_flag, T & V, V & ~T, T & ~V], CATEGORIES[:4], default="contextual_cultural")
    m["error_category"] = np.where(m["correct"], "", cat)
    m["ocr_flag"] = ocr_flag
    m["ocr_conf_bin"] = pd.cut(m["ocr_mean_conf"], [-0.01, 0.35, 0.5, 0.7, 1.01],
                               labels=["<0.35", "0.35-0.5", "0.5-0.7", ">=0.7"]).astype(str)
    m["text_area_bin"] = pd.cut(m["text_area_frac"], [-0.01, 0.0, 0.1, 0.25, 1.01],
                                labels=["none", "<10%", "10-25%", ">25%"]).astype(str)
    m["image_size_bin"] = pd.cut(m[["width", "height"]].max(axis=1), [0, 500, 1000, 1e9],
                                 labels=["<500px", "500-1000px", ">1000px"]).astype(str)
    return m


def category_counts(err: pd.DataFrame) -> pd.DataFrame:
    e = err[~err["correct"]]
    ct = pd.crosstab(e["task"], e["error_category"]).reindex(columns=CATEGORIES, fill_value=0)
    ct["total_errors"] = ct.sum(axis=1)
    return ct.reset_index()


def association_tests(err: pd.DataFrame, attrs=("language_group", "ocr_script", "Type", "has_text", "ocr_conf_bin",
                                                 "text_area_bin", "image_size_bin")) -> pd.DataFrame:
    rows = []
    for task in ["ALL"] + sorted(err["task"].unique()):
        d = err if task == "ALL" else err[err["task"] == task]
        for a in attrs:
            ct = pd.crosstab(d[a].astype(str), ~d["correct"])
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            chi2, p, dof, exp = chi2_contingency(ct)
            rates = (ct[True] / ct.sum(axis=1)).round(3).to_dict() if True in ct.columns else {}
            rows.append({"task": task, "attribute": a, "chi2": chi2, "p_value": p, "dof": dof,
                         "min_expected_count": float(exp.min()),
                         "error_rate_by_level": json.dumps(rates, ensure_ascii=False),
                         "n_by_level": json.dumps(ct.sum(axis=1).to_dict(), ensure_ascii=False)})
    out = pd.DataFrame(rows)
    if len(out):
        out["note"] = np.where(out["min_expected_count"] < 5, "chi-square approximation unreliable (expected<5)", "")
    return out


def manual_review_sample(err: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
    e = err[~err["correct"]].copy()
    per = max(1, n // max(1, e["error_category"].nunique()))
    parts = [g.sample(min(per, len(g)), random_state=seed) for _, g in e.groupby("error_category")]
    s = pd.concat(parts) if parts else e.head(0)
    s = s[["image_id", "task", "true", "pred", "error_category", "language_group", "Type", "ocr_mean_conf", "text"]]
    s["manual_category"] = ""
    s["notes"] = ""
    return s
