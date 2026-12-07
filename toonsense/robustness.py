"""Stage 8b: robustness of the final model under controlled perturbations of the TEST split.

The original test set is never modified: perturbed copies are generated on the fly (deterministic
per meme/type/severity), encoded with the final model's frozen encoders and cached. No model is
trained on perturbed test data. Conditions:
  1 orig text + orig image
  2 perturbed text (5 types x 3 severities) + orig image
  3 orig text + perturbed image (6 types x 3 severities)
  4 perturbed text + perturbed image: every (text type, image type) pair at the same severity
Metrics: Accuracy, macro-F1, absolute drop (orig - pert), relative drop (drop / orig), prediction
flip rate vs. the original prediction (overall and among memes whose input actually changed), by
task, plus a per-language-group breakdown.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .data import text_hash
from .features import load_cached, save_cached
from .image_prep import image_path, load_rgb
from .metrics import classification_metrics
from .perturb_image import IMAGE_PERTURBATIONS, perturb_image
from .perturb_text import TEXT_PERTURBATIONS, perturb_text

SEVERITIES = (1, 2, 3)
PERTURB_VERSION = "v1"


def perturbed_texts(df_test: pd.DataFrame, types=TEXT_PERTURBATIONS) -> pd.DataFrame:
    rows = []
    for ptype in types:
        for s in SEVERITIES:
            for iid, t in zip(df_test["image_id"], df_test["text"]):
                pt = perturb_text(t, ptype, s, iid)
                rows.append({"image_id": int(iid), "ptype": ptype, "severity": s, "text_orig": t, "text_pert": pt,
                             "changed": pt != t})
    return pd.DataFrame(rows)


def extract_perturbed_text(encoder, ptexts: pd.DataFrame, cache_root: Path, batch_size: int = 16) -> dict:
    """{(ptype, severity): X} for the test ids, cached under cache_root/<encoder>/text/."""
    out = {}
    loaded = False
    for (ptype, s), g in ptexts.groupby(["ptype", "severity"], sort=False):
        ids, texts = g["image_id"].tolist(), g["text_pert"].tolist()
        fp = f"{encoder.name}|{PERTURB_VERSION}|" + text_hash(ids, texts)
        hit = load_cached(Path(cache_root) / encoder.name, "text", f"{ptype}_s{s}", ids, fp)
        if hit is not None:
            out[(ptype, s)] = hit[0]
            continue
        if not loaded:
            encoder.load()
            loaded = True
        X = np.concatenate([encoder.encode(texts[b:b + batch_size]) for b in range(0, len(texts), batch_size)])
        save_cached(Path(cache_root) / encoder.name, "text", f"{ptype}_s{s}", ids, X.astype(np.float32),
                    {"input_fingerprint": fp, "ptype": ptype, "severity": s, "encoder": encoder.name})
        out[(ptype, s)] = X.astype(np.float32)
        print(f"  [robust] text {encoder.name} {ptype} s{s}: {X.shape}", flush=True)
    if loaded:
        encoder.unload()
    return out


def extract_perturbed_images(encoder, df_test: pd.DataFrame, images_dir, text_boxes: dict, cache_root: Path,
                             batch_size: int = 8, types=IMAGE_PERTURBATIONS, example_dir: Path | None = None,
                             example_id: int | None = None) -> tuple[dict, pd.DataFrame]:
    """{(ptype, severity): X}; also returns which memes were actually changed (e.g. no text boxes)."""
    ids = df_test["image_id"].tolist()
    out, changed_rows, loaded = {}, [], False
    for ptype in types:
        for s in SEVERITIES:
            h = hashlib.sha1(f"{encoder.name}|{PERTURB_VERSION}|{ptype}|{s}|{','.join(map(str, ids))}".encode())
            fp = h.hexdigest()
            for iid in ids:  # changed flag is cheap to derive without re-encoding
                no_op = ptype == "text_occlusion" and not text_boxes.get(str(iid))
                changed_rows.append({"image_id": int(iid), "ptype": ptype, "severity": s, "changed": not no_op})
            hit = load_cached(Path(cache_root) / encoder.name, "image", f"{ptype}_s{s}", ids, fp)
            if hit is not None:
                out[(ptype, s)] = hit[0]
                continue
            if not loaded:
                encoder.load()
                loaded = True
            feats = []
            for b in range(0, len(ids), batch_size):
                chunk = ids[b:b + batch_size]
                imgs = [perturb_image(load_rgb(image_path(images_dir, i)), ptype, s, i, text_boxes.get(str(i)))
                        for i in chunk]
                if example_dir is not None and example_id in chunk:
                    Path(example_dir).mkdir(parents=True, exist_ok=True)
                    imgs[chunk.index(example_id)].save(Path(example_dir) / f"{example_id}_{ptype}_s{s}.jpg", quality=92)
                feats.append(encoder.encode(imgs))
            X = np.concatenate(feats).astype(np.float32)
            save_cached(Path(cache_root) / encoder.name, "image", f"{ptype}_s{s}", ids, X,
                        {"input_fingerprint": fp, "ptype": ptype, "severity": s, "encoder": encoder.name})
            out[(ptype, s)] = X
            print(f"  [robust] image {encoder.name} {ptype} s{s}: {X.shape}", flush=True)
    if loaded:
        encoder.unload()
    return out, pd.DataFrame(changed_rows)


def _row(task, cond, tp, ip, s, y, pred, pred0, K, base, changed_mask):
    m = classification_metrics(y, pred, K)
    flips = pred != pred0
    return {"task": task, "condition": cond, "text_perturbation": tp, "image_perturbation": ip, "severity": s,
            "accuracy": m["accuracy"], "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
            "abs_drop_accuracy": base["accuracy"] - m["accuracy"], "abs_drop_f1": base["f1"] - m["f1"],
            "rel_drop_accuracy": (base["accuracy"] - m["accuracy"]) / base["accuracy"] if base["accuracy"] else np.nan,
            "rel_drop_f1": (base["f1"] - m["f1"]) / base["f1"] if base["f1"] else np.nan,
            "flip_rate": float(flips.mean()),
            "flip_rate_changed_inputs": float(flips[changed_mask].mean()) if changed_mask.any() else np.nan,
            "n_changed_inputs": int(changed_mask.sum()), "n": int(len(y))}


def evaluate_conditions(model, labels_test: dict, K: dict, Xt0, Xv0, text_feats: dict, image_feats: dict,
                        text_changed: dict, image_changed: dict, groups: np.ndarray | None = None):
    """Returns (long DataFrame over all conditions, per-language-group DataFrame)."""
    rows, grows = [], []

    def add(task, cond, tp, ip, s, Xt, Xv, chg, y, pred0, base, base_g):
        pred = model.predict(task, Xt, Xv)
        rows.append(_row(task, cond, tp, ip, s, y, pred, pred0, K[task], base, chg))
        if groups is not None:
            for g in sorted(set(groups)):
                sel = groups == g
                r = _row(task, cond, tp, ip, s, y[sel], pred[sel], pred0[sel], K[task], base_g[g], chg[sel])
                grows.append({"language_group": g, **r})

    for task, y in labels_test.items():
        pred0 = model.predict(task, Xt0, Xv0)
        base = classification_metrics(y, pred0, K[task])
        base_g = {g: classification_metrics(y[groups == g], pred0[groups == g], K[task])
                  for g in sorted(set(groups))} if groups is not None else {}
        none = np.zeros(len(y), dtype=bool)
        add(task, "1_orig_text+orig_image", "none", "none", 0, Xt0, Xv0, none, y, pred0, base, base_g)
        for (tp, s), Xt in text_feats.items():
            add(task, "2_pert_text+orig_image", tp, "none", s, Xt, Xv0, text_changed[(tp, s)], y, pred0, base, base_g)
        for (ip, s), Xv in image_feats.items():
            add(task, "3_orig_text+pert_image", "none", ip, s, Xt0, Xv, image_changed[(ip, s)], y, pred0, base, base_g)
        for (tp, s), Xt in text_feats.items():
            for (ip, s2), Xv in image_feats.items():
                if s2 == s:
                    chg = text_changed[(tp, s)] | image_changed[(ip, s)]
                    add(task, "4_pert_text+pert_image", tp, ip, s, Xt, Xv, chg, y, pred0, base, base_g)
    return pd.DataFrame(rows), pd.DataFrame(grows)


def changed_masks(changed_df: pd.DataFrame, test_ids: list) -> dict:
    out = {}
    for (p, s), g in changed_df.groupby(["ptype", "severity"]):
        m = dict(zip(g["image_id"], g["changed"]))
        out[(p, s)] = np.array([bool(m[i]) for i in test_ids])
    return out


def summarize_robustness(long: pd.DataFrame) -> pd.DataFrame:
    """Mean over tasks, per (condition, perturbation, severity): F1, drops, flip rate."""
    cols = ["accuracy", "f1", "abs_drop_accuracy", "abs_drop_f1", "rel_drop_f1", "flip_rate", "flip_rate_changed_inputs"]
    return (long.groupby(["condition", "text_perturbation", "image_perturbation", "severity"])[cols]
                .mean().reset_index())
