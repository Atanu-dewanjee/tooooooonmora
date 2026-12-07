"""Image loading and encoder-agnostic preprocessing.

Design choice: memes often carry text near the borders, so instead of the usual
resize-shorter-side + centre-crop we letterbox (pad to square) and then resize.
Encoder-specific normalisation (mean/std, target size) is applied later by each
encoder wrapper, on top of these square images, identically for train/val/test.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PAD_COLOR = (255, 255, 255)  # most CMBan memes have white backgrounds/caption bars


def image_path(images_dir: str | Path, image_id: int | str) -> Path:
    """Resolve an Image ID to its file (handles .jpg/.png/etc.)."""
    images_dir = Path(images_dir)
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = images_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No image for ID {image_id} in {images_dir}")


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image as RGB; transparent pixels are composited onto white."""
    with Image.open(path) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, PAD_COLOR)
            bg.paste(im, mask=im.split()[-1])
            return bg
        return im.convert("RGB")


def pad_to_square(img: Image.Image, fill: tuple[int, int, int] = PAD_COLOR) -> Image.Image:
    """Letterbox to a square canvas, image centred, no content removed."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def square_resize(img: Image.Image, size: int) -> Image.Image:
    """Pad to square then resize to size x size (bicubic)."""
    return pad_to_square(img).resize((size, size), Image.Resampling.BICUBIC)


def downscale_max_side(img: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    """Downscale so the longest side is <= max_side. Returns (image, scale applied)."""
    w, h = img.size
    s = max(w, h)
    if s <= max_side:
        return img, 1.0
    scale = max_side / s
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS), scale


def to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.uint8)
