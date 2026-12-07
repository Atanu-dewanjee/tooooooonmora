"""Access to the processed dataset (output of scripts/prepare_data.py) with leakage guards."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def load_processed(cfg: dict, require_complete_ocr: bool = True) -> pd.DataFrame:
    p = Path(cfg["paths"]["processed"]) / "cmban_processed.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run scripts/prepare_data.py first")
    df = pd.read_csv(p, encoding="utf-8-sig")
    df["image_id"] = df["image_id"].astype(int)
    df["text"] = df["text"].fillna("").astype(str)
    if require_complete_ocr:
        bad = df[df["ocr_status"] != "ok"]
        if len(bad):
            raise RuntimeError(f"{len(bad)} memes have ocr_status != 'ok' (e.g. {bad['image_id'].head(5).tolist()}). "
                               "Finish OCR and re-run prepare_data.py before extracting text features.")
    return df.sort_values("image_id").reset_index(drop=True)


def task_labels(df: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    return {t: df[f"y_{t}"].to_numpy() for t in cfg["tasks"]}


def n_classes(cfg: dict) -> dict[str, int]:
    return {t: len(s["classes"]) for t, s in cfg["tasks"].items()}


def dev_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows usable for model/encoder selection (train + val). Test is never included."""
    return (df["split"] != "test").to_numpy()


def assert_no_test(df: pd.DataFrame, idx: np.ndarray) -> None:
    """Hard guard: raise if any selected row belongs to the held-out test split."""
    if (df["split"].to_numpy()[idx] == "test").any():
        raise AssertionError("Leakage guard: test-split rows used during selection/tuning")


def text_hash(ids, texts) -> str:
    """Fingerprint of the exact text fed to encoders (invalidates caches if OCR/post-processing changes)."""
    h = hashlib.sha1()
    for i, t in zip(ids, texts):
        h.update(f"{i}\t{t}\n".encode("utf-8"))
    return h.hexdigest()
