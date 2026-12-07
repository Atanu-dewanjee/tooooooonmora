"""Load, clean and encode CMBan annotations. The original Excel file is only read."""
from __future__ import annotations

import pandas as pd

# Spelling variants observed in the 'Sarcastic' column (Stage 1 inspection).
# 'Sarcastic' (1 row) -> 'Little Sarcastic' per the user's decision (2026-12-05).
SARCASM_FIXES = {
    "little sarcastic": "Little Sarcastic",
    "light sarcastic": "Little Sarcastic",
    "sarcastic": "Little Sarcastic",
    "not sarcastic": "Not Sarcastic",
    "very sarcastic": "Very Sarcastic",
}


def normalize_language_tag(v) -> str:
    """'Bangla,English' -> 'Bangla, English'; NaN -> 'Unspecified'."""
    if pd.isna(v) or not str(v).strip():
        return "Unspecified"
    parts = [p.strip() for p in str(v).split(",") if p.strip()]
    return ", ".join(parts)


def language_group(tag: str) -> str:
    """Coarse language group used for per-group reporting."""
    if tag == "Unspecified":
        return "Unspecified"
    parts = set(p.strip() for p in tag.split(","))
    if parts == {"Bangla"}:
        return "Bangla"
    if parts == {"English"}:
        return "English"
    if "Banglish" in parts:
        return "Banglish/Romanized"
    return "Code-mixed (Bangla+English)"


def load_annotations(cfg: dict) -> pd.DataFrame:
    """Return the raw annotations with a normalised 'image_id' column (no cleaning)."""
    df = pd.read_excel(cfg["paths"]["annotations"])
    df = df.rename(columns={"Image ID": "image_id"})
    df["image_id"] = df["image_id"].astype(int)
    return df


def clean_annotations(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean labels and add integer-encoded task columns.

    Returns (clean_df, change_log) where change_log lists every value that was altered.
    Raises ValueError if any label falls outside the configured class sets.
    """
    out = df.copy()
    changes = []

    for task, spec in cfg["tasks"].items():
        col = spec["column"]
        raw = out[col].astype(str).str.strip()
        if task == "sarcasm":
            fixed = raw.str.lower().map(SARCASM_FIXES).fillna(raw)
        else:
            fixed = raw
        for iid, before, after in zip(out["image_id"], out[col], fixed):
            if str(before) != after:
                changes.append({"image_id": iid, "column": col, "before": before, "after": after})
        bad = sorted(set(fixed) - set(spec["classes"]))
        if bad:
            raise ValueError(f"{col}: unexpected labels {bad}")
        out[col] = fixed
        out[f"y_{task}"] = fixed.map({c: i for i, c in enumerate(spec["classes"])}).astype(int)

    tags = out["Languages"].map(normalize_language_tag)
    for iid, before, after in zip(out["image_id"], out["Languages"], tags):
        if not (pd.isna(before) and after == "Unspecified") and str(before) != after:
            changes.append({"image_id": iid, "column": "Languages", "before": before, "after": after})
    out["language_tag"] = tags
    out["language_group"] = tags.map(language_group)
    return out, pd.DataFrame(changes, columns=["image_id", "column", "before", "after"])


def task_names(cfg: dict) -> list[str]:
    return list(cfg["tasks"].keys())
