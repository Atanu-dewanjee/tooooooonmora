"""Frozen pretrained encoders (text and image) with a common interface.

Every encoder exposes:
    name, modality, model_id
    load()                       -> loads weights (CPU or CUDA if available), eval mode, no grad
    encode(batch) -> np.ndarray  -> (B, D) float32 features; batch = list[str] or list[PIL.Image]
    meta() -> dict               -> everything needed to reproduce the features
    unload()                     -> frees memory (one encoder resident at a time on this 7.7 GB machine)
"""
from __future__ import annotations

from .image import IMAGE_ENCODERS, build_image_encoder
from .text import TEXT_ENCODERS, build_text_encoder


def build_encoder(modality: str, name: str):
    if modality == "text":
        return build_text_encoder(name)
    if modality == "image":
        return build_image_encoder(name)
    raise ValueError(modality)


def registry(modality: str) -> dict:
    return TEXT_ENCODERS if modality == "text" else IMAGE_ENCODERS
