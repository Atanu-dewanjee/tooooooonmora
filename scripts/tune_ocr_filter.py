"""Choose OCR post-processing confidence thresholds on the TRAIN split only.

No task labels are used. Two label-free proxies based on the 'Languages' metadata:
  text_recall  = % of train memes annotated with a language that end up with non-empty text
  noise_rate   = % of train memes with NO language annotation (verified to be text-free memes
                 in Stage 1/2 spot checks) that wrongly end up with text
Also reported: mean kept detections and mean text length per meme.

Output: data/processed/ocr_filter_grid.csv (+ printed table and recommendation).
Selection rule: highest text_recall subject to noise_rate <= max_noise; ties -> higher thresholds.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config  # noqa: E402
from toonsense.labels import clean_annotations, load_annotations  # noqa: E402
from toonsense.ocr import load_all_caches  # noqa: E402
from toonsense.splits import make_splits  # noqa: E402
from toonsense.text_prep import process_record  # noqa: E402

BN_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
EN_GRID = [0.10, 0.20, 0.30, 0.40, 0.50]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-noise", type=float, default=10.0, help="max noise_rate (%%) allowed")
    args = ap.parse_args()

    cfg = load_config()
    df, _ = clean_annotations(load_annotations(cfg), cfg)
    sp = cfg["splits"]
    strat_cols = [s["column"] for s in cfg["tasks"].values()] + ["language_group", "Type"]
    splits = make_splits(df, strat_cols, sp["test_size"], sp["val_size"], sp["cv_folds"], sp["cv_seeds"], cfg["seed"])
    train_ids = set(splits.loc[splits["split"] == "train", "image_id"].astype(str))

    cache = load_all_caches(Path(cfg["paths"]["processed"]) / "ocr_raw.jsonl")
    tagged = dict(zip(df["image_id"].astype(str), df["language_group"] != "Unspecified"))
    ids = [i for i in cache if i in train_ids]
    n_tag = sum(tagged[i] for i in ids)
    print(f"[tune] train images with OCR: {len(ids)} (language-tagged {n_tag}, untagged {len(ids) - n_tag})")

    rows = []
    for bn, en in itertools.product(BN_GRID, EN_GRID):
        recs = {i: process_record(cache[i], bn, en, cfg["ocr"]["min_letters"]) for i in ids}
        has = pd.Series({i: r["has_text"] for i, r in recs.items()})
        tg = pd.Series({i: tagged[i] for i in ids})
        rows.append({
            "min_conf_bn": bn, "min_conf_en": en,
            "text_recall": round(100 * has[tg].mean(), 1) if tg.any() else None,
            "noise_rate": round(100 * has[~tg].mean(), 1) if (~tg).any() else None,
            "mean_kept": round(sum(r["ocr_n_kept"] for r in recs.values()) / len(recs), 2),
            "mean_chars": round(sum(len(r["text"]) for r in recs.values()) / len(recs), 1),
        })
    grid = pd.DataFrame(rows)
    out = Path(cfg["paths"]["processed"]) / "ocr_filter_grid.csv"
    grid.to_csv(out, index=False)
    print(grid.to_string(index=False))

    ok = grid[grid["noise_rate"].fillna(0) <= args.max_noise]
    if ok.empty:
        print(f"[tune] no setting meets noise_rate <= {args.max_noise}%")
        return
    best = ok.sort_values(["text_recall", "min_conf_bn", "min_conf_en"], ascending=[False, False, False]).iloc[0]
    print(f"[tune] recommended: min_confidence_bn={best.min_conf_bn}, min_confidence_en={best.min_conf_en} "
          f"(text_recall {best.text_recall}%, noise_rate {best.noise_rate}%)  -> {out}")


if __name__ == "__main__":
    main()
