"""Stage 3b/4: compare cached encoder features of one modality and select the top-3.

    python scripts/run_encoder_comparison.py --modality text    -> experiments/01_text_encoders/
    python scripts/run_encoder_comparison.py --modality image   -> experiments/02_image_encoders/

Requires full (non-smoke) feature caches from scripts/extract_features.py. Missing or stale
caches are reported and the run stops (no silent partial comparison).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.comparison import compare_encoders  # noqa: E402
from toonsense.config import load_config, set_seed, setup_cache_dirs  # noqa: E402
from toonsense.data import load_processed  # noqa: E402
from toonsense.encoders import registry  # noqa: E402
from toonsense.features import load_modality_features  # noqa: E402

OUT = {"text": "01_text_encoders", "image": "02_image_encoders"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["text", "image"], required=True)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--protocol", choices=["cv", "holdout"], default=None)
    args = ap.parse_args()

    cfg = load_config()
    dirs = setup_cache_dirs(cfg)
    set_seed(cfg["seed"])
    sel_cfg = cfg["selection"]
    protocol = args.protocol or sel_cfg["protocol"]
    df = load_processed(cfg, require_complete_ocr=(args.modality == "text"))
    names = args.encoders or list(registry(args.modality))
    feats, metas, missing = load_modality_features(cfg, dirs["embeddings"], df, args.modality, names)
    if missing:
        sys.exit(f"[compare] missing/stale feature caches for {missing}: run "
                 f"scripts/extract_features.py --modality {args.modality} --encoders {' '.join(missing)}")
    if len(feats) < sel_cfg["top_k"]:
        sys.exit(f"[compare] need at least {sel_cfg['top_k']} encoders, have {len(feats)}")

    out = Path(cfg["paths"]["experiments"]) / OUT[args.modality]
    compare_encoders(args.modality, feats, metas, df, cfg, out, protocol=protocol, top_k=sel_cfg["top_k"],
                     C_grid=tuple(sel_cfg["probe_C_grid"]))
    print(f"[compare] results in {out}")


if __name__ == "__main__":
    main()
