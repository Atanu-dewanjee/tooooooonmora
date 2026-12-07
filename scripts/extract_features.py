"""Stage 3a: extract and cache frozen-encoder features (one branch per modality).

The text and image branches are independent processes and can run in parallel:
    python scripts/extract_features.py --modality text
    python scripts/extract_features.py --modality image
Options:
    --encoders xlmr_base mbert     subset (default: all registered for the modality)
    --force                        re-extract even if a valid cache exists
    --limit 16 --smoke             smoke test on the first N memes -> cache/embeddings_smoke (never used by experiments)
On this CPU-only machine, running both branches at once roughly halves each one's speed
(see Stage 2 OCR measurement), so sequential runs are recommended here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config, set_seed, setup_cache_dirs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["text", "image"], required=True)
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="required with --limit; allows incomplete OCR")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.limit and not args.smoke:
        ap.error("--limit is only allowed together with --smoke (partial caches must never feed experiments)")

    cfg = load_config()
    dirs = setup_cache_dirs(cfg)  # before any transformers/torchvision import
    set_seed(cfg["seed"])
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    import transformers

    from toonsense.data import load_processed, text_hash
    from toonsense.encoders import build_encoder, registry
    from toonsense.features import (extract, image_fingerprint, image_inputs_fn, load_cached, save_cached,
                                    text_inputs_fn)

    cache_dir = dirs["embeddings"] if not args.smoke else Path(cfg["paths"]["cache"]) / "embeddings_smoke"
    df = load_processed(cfg, require_complete_ocr=not args.smoke)
    if args.limit:
        df = df.head(args.limit)
    ids = df["image_id"].tolist()
    names = args.encoders or list(registry(args.modality))
    bs = args.batch_size or (16 if args.modality == "text" else 8)
    print(f"[extract] modality={args.modality} encoders={names} n={len(ids)} batch={bs} "
          f"threads={torch.get_num_threads()} cache={cache_dir}")

    if args.modality == "text":
        id_to_text = dict(zip(df["image_id"], df["text"]))
        fp_all = text_hash(ids, [id_to_text[i] for i in ids])
        inputs_fn = text_inputs_fn(id_to_text)

    failures = {}
    for name in names:
        fp = fp_all if args.modality == "text" else image_fingerprint(ids, cfg["paths"]["images"], name)
        if not args.force and load_cached(cache_dir, args.modality, name, ids, fp) is not None:
            print(f"[extract] {name}: valid cache found - skipped (use --force to redo)")
            continue
        if args.modality == "image":
            inputs_fn = image_inputs_fn(cfg["paths"]["images"])
        enc = build_encoder(args.modality, name)
        try:
            X, timing = extract(enc, ids, inputs_fn, bs)
            meta = {**enc.meta(), "timing": timing, "input_fingerprint": fp, "n": len(ids), "dim": int(X.shape[1]),
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke": bool(args.smoke),
                    "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
            save_cached(cache_dir, args.modality, name, ids, X, meta)
            print(f"[extract] {name}: X={X.shape} encode={timing['encode_seconds']}s "
                  f"({timing['inference_ms_per_sample']} ms/sample)"
                  + (f" truncated={meta['truncated_pct']}% unk={meta['unk_token_pct']}%" if args.modality == "text" else ""))
        except Exception as e:  # reported, never silently skipped
            failures[name] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            enc.unload()

    if failures:
        fp = Path(cache_dir) / args.modality / "_failures.json"
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"[extract] FAILED encoders: {failures}")
        sys.exit(1)
    print("[extract] done")


if __name__ == "__main__":
    main()
