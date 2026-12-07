"""Controlled visual perturbations (severity 1-3), deterministic per (meme, type, severity).

  blur               Gaussian blur, radius 0.5% / 1% / 2% of the longer side
  crop               random crop keeping 90% / 80% / 65% of the area (aspect kept, random offset)
  downsample         shrink to 1/2, 1/4, 1/8 of the size, then upsample back (bicubic)
  jpeg               JPEG re-compression at quality 30 / 15 / 5
  text_occlusion     black out 1/3, 2/3, all OCR text boxes (Stage 2 boxes; no-op if no text detected)
  visual_occlusion   mid-grey rectangles over 10% / 20% / 35% of the image, placed away from text boxes when possible
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .perturb_text import rng_for

IMAGE_PERTURBATIONS = ("blur", "crop", "downsample", "jpeg", "text_occlusion", "visual_occlusion")
BLUR = {1: 0.005, 2: 0.01, 3: 0.02}
CROP_AREA = {1: 0.90, 2: 0.80, 3: 0.65}
DOWN = {1: 2, 2: 4, 3: 8}
JPEG_Q = {1: 30, 2: 15, 3: 5}
TEXT_FRAC = {1: 1 / 3, 2: 2 / 3, 3: 1.0}
OCC_AREA = {1: 0.10, 2: 0.20, 3: 0.35}


def _box_rect(box) -> tuple[int, int, int, int]:
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    return int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys)))


def _overlap(a, b) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def perturb_image(img: Image.Image, ptype: str, severity: int, key, text_boxes=None) -> Image.Image:
    rng = rng_for(key, ptype, severity)
    W, H = img.size
    img = img.convert("RGB")
    if ptype == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=max(0.5, BLUR[severity] * max(W, H))))
    if ptype == "crop":
        s = np.sqrt(CROP_AREA[severity])
        cw, ch = max(1, int(W * s)), max(1, int(H * s))
        x0, y0 = int(rng.integers(0, W - cw + 1)), int(rng.integers(0, H - ch + 1))
        return img.crop((x0, y0, x0 + cw, y0 + ch))
    if ptype == "downsample":
        f = DOWN[severity]
        small = img.resize((max(1, W // f), max(1, H // f)), Image.Resampling.BICUBIC)
        return small.resize((W, H), Image.Resampling.BICUBIC)
    if ptype == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_Q[severity])
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if ptype == "text_occlusion":
        boxes = [_box_rect(b) for b in (text_boxes or [])]
        if not boxes:
            return img
        k = max(1, int(round(TEXT_FRAC[severity] * len(boxes))))
        chosen = rng.choice(len(boxes), size=min(k, len(boxes)), replace=False)
        out = img.copy()
        d = ImageDraw.Draw(out)
        for j in chosen:
            d.rectangle(boxes[j], fill=(0, 0, 0))
        return out
    if ptype == "visual_occlusion":
        boxes = [_box_rect(b) for b in (text_boxes or [])]
        out = img.copy()
        d = ImageDraw.Draw(out)
        target, covered, tries = OCC_AREA[severity] * W * H, 0.0, 0
        side = int(np.sqrt(OCC_AREA[severity] * W * H / 3))  # ~3 patches
        while covered < target and tries < 200:
            tries += 1
            pw, ph = min(W, max(4, side)), min(H, max(4, side))
            x0, y0 = int(rng.integers(0, W - pw + 1)), int(rng.integers(0, H - ph + 1))
            rect = (x0, y0, x0 + pw, y0 + ph)
            if tries < 150 and any(_overlap(rect, b) > 0 for b in boxes):
                continue  # prefer non-text regions
            d.rectangle(rect, fill=(128, 128, 128))
            covered += pw * ph
        return out
    raise ValueError(ptype)
