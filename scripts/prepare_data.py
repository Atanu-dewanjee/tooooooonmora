"""Stage 2b: build the processed CMBan dataset (labels + OCR text + splits).

Reads the original xlsx/images (never modifies them) and the OCR cache produced by
scripts/run_ocr.py. Writes everything to data/processed/:

    cmban_processed.csv     one row per meme: labels, encoded labels, language group, text, OCR stats, split, CV folds
    text_boxes.json         kept OCR boxes per image (for text-region occlusion later)
    label_changes.csv       every label value that was cleaned (before -> after)
    image_validation.csv    per-image load check and size
    split_distribution.csv  class counts / % per split
    ocr_summary.csv         OCR coverage by annotated language group
    ocr_review_sample.csv   50 memes (10 per language group) for manual OCR-error measurement
    data_prep_report.json   key numbers + config snapshot
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config, set_seed  # noqa: E402
from toonsense.image_prep import image_path, load_rgb  # noqa: E402
from toonsense.labels import clean_annotations, load_annotations  # noqa: E402
from toonsense.ocr import load_all_caches  # noqa: E402
from toonsense.splits import distribution_table, make_splits  # noqa: E402
from toonsense.text_prep import process_record  # noqa: E402

CSV_KW = dict(index=False, encoding="utf-8-sig")  # BOM so Excel displays Bangla correctly


def validate_images(df: pd.DataFrame, images_dir: str) -> pd.DataFrame:
    rows = []
    for iid in df["image_id"]:
        rec = {"image_id": iid, "file": None, "ok": False, "width": None, "height": None, "error": None}
        try:
            p = image_path(images_dir, iid)
            rec["file"] = p.name
            img = load_rgb(p)
            rec.update(ok=True, width=img.size[0], height=img.size[1])
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["processed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"config": cfg}

    # 1. labels
    raw = load_annotations(cfg)
    df, changes = clean_annotations(raw, cfg)
    changes.to_csv(out_dir / "label_changes.csv", **CSV_KW)
    report["n_annotations"] = len(df)
    report["n_label_changes"] = changes.groupby("column").size().to_dict()
    print(f"[labels] {len(df)} rows, {len(changes)} cleaned values: {report['n_label_changes']}")

    # 2. images
    iv = validate_images(df, cfg["paths"]["images"])
    iv.to_csv(out_dir / "image_validation.csv", **CSV_KW)
    bad = iv[~iv["ok"]]
    report["n_images_ok"], report["n_images_bad"] = int(iv["ok"].sum()), len(bad)
    print(f"[images] ok={iv['ok'].sum()} bad={len(bad)}")
    if len(bad):
        print(bad.to_string())
    df = df.merge(iv[["image_id", "file", "width", "height"]], on="image_id")
    df = df[df["image_id"].isin(iv.loc[iv["ok"], "image_id"])].copy()

    # 3. OCR text
    cache = load_all_caches(Path(cfg["paths"]["processed"]) / "ocr_raw.jsonl")
    missing = [i for i in df["image_id"] if str(i) not in cache]
    report["n_ocr_missing"] = len(missing)
    if missing:
        print(f"[ocr] WARNING: {len(missing)} images not yet OCR'd - text fields will be empty for them "
              f"and ocr_status='missing'. Re-run after scripts/run_ocr.py finishes.")
    oc = cfg["ocr"]
    text_rows, boxes = [], {}
    for iid in df["image_id"]:
        rec = cache.get(str(iid))
        if rec is None:
            text_rows.append({"image_id": iid, "ocr_status": "missing"})
            continue
        r = process_record(rec, oc["min_confidence_bn"], oc["min_confidence_en"], oc["min_letters"])
        boxes[str(iid)] = r.pop("text_boxes")
        r["ocr_status"] = "error" if r["ocr_error"] else "ok"
        text_rows.append({"image_id": iid, **r})
    df = df.merge(pd.DataFrame(text_rows), on="image_id", how="left")
    with open(out_dir / "text_boxes.json", "w", encoding="utf-8") as f:
        json.dump(boxes, f)

    # 4. splits (label-only; independent of OCR)
    sp = cfg["splits"]
    strat_cols = [s["column"] for s in cfg["tasks"].values()] + ["language_group", "Type"]
    splits = make_splits(df, strat_cols, sp["test_size"], sp["val_size"], sp["cv_folds"], sp["cv_seeds"], cfg["seed"])
    df = df.merge(splits, on="image_id")
    dist = distribution_table(df, "split", strat_cols)
    dist.to_csv(out_dir / "split_distribution.csv", **CSV_KW)
    report["split_sizes"] = df["split"].value_counts().to_dict()
    print(f"[splits] {report['split_sizes']}")

    # 5. OCR summary by annotated language group
    ok = df[df["ocr_status"] == "ok"]
    if len(ok):
        summ = (ok.groupby("language_group")
                  .agg(n=("image_id", "size"),
                       has_text_pct=("has_text", lambda s: round(100 * s.mean(), 1)),
                       mean_conf=("ocr_mean_conf", "mean"),
                       mean_detections_kept=("ocr_n_kept", "mean"))
                  .round(3))
        scripts = pd.crosstab(ok["language_group"], ok["ocr_script"], normalize="index").mul(100).round(1)
        summ = summ.join(scripts.add_prefix("script_pct_"))
        summ.to_csv(out_dir / "ocr_summary.csv", encoding="utf-8-sig")
        report["ocr"] = {
            "n_ok": len(ok),
            "n_error": int((df["ocr_status"] == "error").sum()),
            "n_with_text": int(ok["has_text"].sum()),
            "n_empty_text": int((~ok["has_text"].astype(bool)).sum()),
            "mean_conf": round(float(ok["ocr_mean_conf"].mean()), 4),
            "script_counts": ok["ocr_script"].value_counts().to_dict(),
        }
        print("[ocr] summary by annotated language group:\n" + summ.to_string())

        # OCR review sheet: random sample per language group for manual transcription,
        # so OCR error rate can be measured and reported (never used for training/selection).
        n_per = 10
        parts = [g.sample(min(n_per, len(g)), random_state=cfg["seed"]) for _, g in ok.groupby("language_group")]
        sample = pd.concat(parts)[["image_id", "file", "language_group", "language_tag", "text", "text_all",
                                   "ocr_mean_conf"]].copy()
        sample["manual_transcription"] = ""
        sample.to_csv(out_dir / "ocr_review_sample.csv", **CSV_KW)

    df.to_csv(out_dir / "cmban_processed.csv", **CSV_KW)
    with open(out_dir / "data_prep_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
