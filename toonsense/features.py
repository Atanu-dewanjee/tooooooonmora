"""Feature extraction with an on-disk embedding cache.

cache/embeddings/<modality>/<encoder>.npz   ids (int64), X (float32 N x D)
cache/embeddings/<modality>/<encoder>.json  encoder meta, input fingerprint, timing

A cache entry is reused only if its ids AND input fingerprint match (e.g. text features
are recomputed automatically if OCR post-processing changes the text).
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .image_prep import image_path, load_rgb


def cache_paths(cache_dir: str | Path, modality: str, name: str) -> tuple[Path, Path]:
    d = Path(cache_dir) / modality
    return d / f"{name}.npz", d / f"{name}.json"


def image_fingerprint(ids, images_dir: str | Path, encoder_name: str) -> str:
    """Cheap fingerprint of image inputs: file names + sizes + preprocessing version."""
    h = hashlib.sha1(f"pad-square-white-v1|{encoder_name}".encode())
    for i in ids:
        p = image_path(images_dir, i)
        h.update(f"{i}\t{p.name}\t{p.stat().st_size}\n".encode())
    return h.hexdigest()


def load_cached(cache_dir, modality, name, ids, fingerprint) -> tuple[np.ndarray, dict] | None:
    npz, meta = cache_paths(cache_dir, modality, name)
    if not (npz.exists() and meta.exists()):
        return None
    m = json.loads(meta.read_text(encoding="utf-8"))
    if m.get("input_fingerprint") != fingerprint:
        return None
    z = np.load(npz)
    if not np.array_equal(z["ids"], np.asarray(ids, dtype=np.int64)):
        return None
    return z["X"], m


def extract(encoder, ids, inputs_fn, batch_size: int, log_every: int = 10) -> tuple[np.ndarray, dict]:
    """Run encoder over ids in batches. inputs_fn(list_of_ids) -> list of encoder inputs.

    Timing: 'load_seconds' (weights), 'encode_seconds' (forward passes only),
    'total_seconds' (incl. input loading), 'inference_ms_per_sample' = encode_seconds / N.
    """
    import torch

    t0 = time.perf_counter()
    encoder.load()
    load_s = time.perf_counter() - t0
    feats, enc_s = [], 0.0
    t_all = time.perf_counter()
    n_batches = (len(ids) + batch_size - 1) // batch_size
    for b in range(n_batches):
        chunk = ids[b * batch_size:(b + 1) * batch_size]
        inputs = inputs_fn(chunk)
        t = time.perf_counter()
        feats.append(encoder.encode(inputs))
        enc_s += time.perf_counter() - t
        if (b + 1) % log_every == 0 or b + 1 == n_batches:
            done = min((b + 1) * batch_size, len(ids))
            print(f"  [{encoder.name}] {done}/{len(ids)}  {1000 * enc_s / done:.0f} ms/sample", flush=True)
    X = np.concatenate(feats).astype(np.float32)
    timing = {
        "load_seconds": round(load_s, 2), "encode_seconds": round(enc_s, 2),
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "inference_ms_per_sample": round(1000 * enc_s / len(ids), 2), "batch_size": batch_size,
        "device": getattr(encoder, "device", "cpu"), "torch_threads": torch.get_num_threads(),
        "cpu": platform.processor(),
    }
    return X, timing


def save_cached(cache_dir, modality, name, ids, X, meta: dict) -> None:
    npz, mp = cache_paths(cache_dir, modality, name)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, ids=np.asarray(ids, dtype=np.int64), X=X)
    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_modality_features(cfg: dict, cache_dir, df, modality: str, names: list[str]):
    """Load valid full caches for `names`. Returns (feats, metas, missing_names)."""
    from .data import text_hash

    ids = df["image_id"].tolist()
    feats, metas, missing = {}, {}, []
    for n in names:
        fp = text_hash(ids, df["text"].tolist()) if modality == "text" else image_fingerprint(ids, cfg["paths"]["images"], n)
        hit = load_cached(cache_dir, modality, n, ids, fp)
        if hit is None:
            missing.append(n)
        else:
            feats[n], metas[n] = hit
    return feats, metas, missing


def text_inputs_fn(id_to_text: dict):
    return lambda chunk: [id_to_text[i] for i in chunk]


def image_inputs_fn(images_dir):
    return lambda chunk: [load_rgb(image_path(images_dir, i)) for i in chunk]
