"""Stages 5-7: multimodal encoder pairs -> fusion strategies -> classifiers.

    python scripts/run_multimodal_stage.py --stage pairs        # Stage 5 -> experiments/03_multimodal_pairs/
    python scripts/run_multimodal_stage.py --stage fusion       # Stage 6 -> experiments/04_fusion_strategies/
    python scripts/run_multimodal_stage.py --stage classifiers  # Stage 7 -> experiments/05_classifiers/ (+ 06_final_model/)

Each stage reads the previous stage's selection file and refuses to run if it is missing,
so the order (and the "selected on dev only" chain) cannot be skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config, set_seed, setup_cache_dirs  # noqa: E402
from toonsense.data import load_processed  # noqa: E402
from toonsense.features import load_modality_features  # noqa: E402

DIRS = {"text": "01_text_encoders", "image": "02_image_encoders", "pairs": "03_multimodal_pairs",
        "fusion": "04_fusion_strategies", "classifiers": "05_classifiers"}


def read_json(path: Path, what: str) -> dict:
    if not path.exists():
        sys.exit(f"[stage] {what} not found at {path} - run the previous stage first")
    return json.loads(path.read_text(encoding="utf-8"))


def load_feats(cfg, dirs, df, modality, names):
    feats, metas, missing = load_modality_features(cfg, dirs["embeddings"], df, modality, names)
    if missing:
        sys.exit(f"[stage] missing/stale {modality} caches for {missing}: run scripts/extract_features.py")
    return feats, metas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pairs", "fusion", "classifiers"], required=True)
    args = ap.parse_args()
    cfg = load_config()
    dirs = setup_cache_dirs(cfg)
    set_seed(cfg["seed"])
    from toonsense.stages import compare_classifiers, compare_fusions, compare_pairs

    exp = Path(cfg["paths"]["experiments"])
    df = load_processed(cfg, require_complete_ocr=True)
    k = cfg["selection"]["top_k"]

    if args.stage == "pairs":
        tt = read_json(exp / DIRS["text"] / f"top{k}.json", "text top-k selection")["selected"]
        ti = read_json(exp / DIRS["image"] / f"top{k}.json", "image top-k selection")["selected"]
        if len(tt) * len(ti) != k * k:
            sys.exit(f"[stage5] expected {k}x{k} pairs, got {len(tt)}x{len(ti)}")
        ft, mt = load_feats(cfg, dirs, df, "text", tt)
        fi, mi = load_feats(cfg, dirs, df, "image", ti)
        import pandas as pd

        uni = (pd.read_csv(exp / DIRS["text"] / "cv_summary_per_task.csv"),
               pd.read_csv(exp / DIRS["image"] / "cv_summary_per_task.csv"))
        compare_pairs(tt, ti, ft, fi, mt, mi, df, cfg, exp / DIRS["pairs"],
                      C_grid=tuple(cfg["selection"]["probe_C_grid"]), unimodal_summaries=uni)

    elif args.stage == "fusion":
        s5 = read_json(exp / DIRS["pairs"] / "selection.json", "Stage 5 selection")
        t, i = s5["text_encoder"], s5["image_encoder"]
        ft, _ = load_feats(cfg, dirs, df, "text", [t])
        fi, _ = load_feats(cfg, dirs, df, "image", [i])
        compare_fusions(t, i, ft[t], fi[i], df, cfg, exp / DIRS["fusion"], cfg["fusion"]["grids"],
                        cfg["fusion"]["neural"])

    else:
        s6 = read_json(exp / DIRS["fusion"] / "selection.json", "Stage 6 selection")
        t, i, fk = s6["text_encoder"], s6["image_encoder"], s6["best_fusion"]
        ft, _ = load_feats(cfg, dirs, df, "text", [t])
        fi, _ = load_feats(cfg, dirs, df, "image", [i])
        compare_classifiers(fk, s6["selected_hyperparameters"][fk], t, i, ft[t], fi[i], df, cfg,
                            exp / DIRS["classifiers"], cfg["classifiers"]["grids"], cfg["fusion"]["neural"])


if __name__ == "__main__":
    main()
