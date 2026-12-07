"""Stage 2a: extract meme text with EasyOCR (resumable).

Usage:
    python scripts/run_ocr.py                 # all images
    python scripts/run_ocr.py --ids 4 86 102  # selected IDs (e.g. a smoke test)
    python scripts/run_ocr.py --out data/processed/ocr_smoke.jsonl --ids 4 86
    # two parallel processes (CPU): run both commands at the same time.
    # NOTE: on the 4-core i5-1135G7 laptop this was SLOWER (~12.5 s/img vs ~9.9 s/img single
    # process, measured 2026-12-05), so the default single process is used. Kept for bigger CPUs.
    python scripts/run_ocr.py --shard 0 --n-shards 2 --threads 2
    python scripts/run_ocr.py --shard 1 --n-shards 2 --threads 2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import PROJECT_ROOT, load_config, setup_cache_dirs  # noqa: E402
from toonsense.labels import load_annotations  # noqa: E402
from toonsense.ocr import run_ocr  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="subset of Image IDs")
    ap.add_argument("--out", default=None, help="cache JSONL (default data/processed/ocr_raw.jsonl)")
    ap.add_argument("--shard", type=int, default=0, help="this process's shard index")
    ap.add_argument("--n-shards", type=int, default=1, help="number of parallel OCR processes")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads for this process")
    args = ap.parse_args()
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)

    cfg = load_config()
    dirs = setup_cache_dirs(cfg)
    out = Path(args.out) if args.out else Path(cfg["paths"]["processed"]) / "ocr_raw.jsonl"
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    ids = args.ids or load_annotations(cfg)["image_id"].astype(str).tolist()
    run_ocr(ids, cfg["paths"]["images"], out, dirs["easyocr"], cfg["ocr"]["max_side"],
            shard=args.shard, n_shards=args.n_shards)
    print(f"[ocr] cache: {out}")


if __name__ == "__main__":
    main()
