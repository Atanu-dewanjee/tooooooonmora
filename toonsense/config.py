"""Configuration loading, project paths, cache locations and seeding."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # resolve paths against the project root
    cfg["paths"] = {k: str(PROJECT_ROOT / v) for k, v in cfg["paths"].items()}
    return cfg


def setup_cache_dirs(cfg: dict) -> dict[str, Path]:
    """Point Hugging Face / torch / EasyOCR caches at the project cache dir (on E:).

    Must be called before importing transformers / torchvision model weights.
    """
    cache = Path(cfg["paths"]["cache"])
    dirs = {
        "hf": cache / "hf",
        "torch": cache / "torch",
        "easyocr": cache / "easyocr",
        "embeddings": cache / "embeddings",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(dirs["hf"]))
    os.environ.setdefault("TORCH_HOME", str(dirs["torch"]))
    return dirs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
