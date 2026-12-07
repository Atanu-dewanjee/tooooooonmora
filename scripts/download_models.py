"""Download all encoder weights into the project cache (network-bound, low RAM/CPU).

Safe to run while other CPU jobs (e.g. OCR) are running, unlike feature extraction, which
loads models into RAM. Fetches config/tokenizer files plus ONE weight format per repo
(safetensors if available, else PyTorch .bin) - TF/Flax/ONNX duplicates are skipped.

    python scripts/download_models.py                 # everything
    python scripts/download_models.py --only clip_b32 mbert
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config, setup_cache_dirs  # noqa: E402

AUX = (".json", ".txt", ".model", "sentencepiece.bpe.model", "vocab", "merges")


def pick_files(files: list[str]) -> list[str]:
    top = [f for f in files if "/" not in f]  # skip subfolders (onnx/, openvino/, ...)
    st = [f for f in top if f.endswith(".safetensors")]
    weights = st or [f for f in top if f.endswith(".bin") and "pytorch_model" in f]
    aux = [f for f in top if f.endswith(AUX) and not f.startswith(("tf_", "flax_"))]
    return sorted(set(weights + aux))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    cfg = load_config()
    setup_cache_dirs(cfg)  # sets HF_HOME / TORCH_HOME before importing hub libraries
    from huggingface_hub import hf_hub_download, list_repo_files

    from toonsense.encoders import IMAGE_ENCODERS, TEXT_ENCODERS

    specs = {**TEXT_ENCODERS, **IMAGE_ENCODERS}
    names = args.only or list(specs)
    failed = {}
    for name in names:
        mid = specs[name]["model_id"]
        t = time.perf_counter()
        try:
            if specs[name].get("family") == "torchvision":
                from torchvision.models import ResNet50_Weights

                ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)
                print(f"[download] {name}: torchvision weights ok ({time.perf_counter() - t:.0f}s)", flush=True)
                continue
            files = pick_files(list_repo_files(mid))
            for f in files:
                hf_hub_download(mid, f)
            print(f"[download] {name} ({mid}): {len(files)} files ok ({time.perf_counter() - t:.0f}s) {files}",
                  flush=True)
        except Exception as e:
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"[download] {name} FAILED: {failed[name]}", flush=True)
    if failed:
        sys.exit(f"[download] failures: {failed}")
    print("[download] all done")


if __name__ == "__main__":
    main()
