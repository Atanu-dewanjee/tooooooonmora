"""EasyOCR text extraction with a resumable raw cache.

Pipeline per image:
  1. Text boxes are detected once (CRAFT detector from the Bangla+English reader).
  2. Every box is recognised by TWO recognisers: the joint Bangla+English model ('bn')
     and the English-only model ('en'). In the Stage 2 smoke test the joint model
     handled Bangla script well but garbled Latin text ("bad day" -> "Dad daj"),
     while the English model read Latin text correctly.
  3. Both readings are stored. The choice between them is made later
     (text_prep.choose_reading) so it is transparent and can be revised without re-OCR.

Boxes are stored in ORIGINAL image coordinates (used later for text-region occlusion).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .image_prep import downscale_max_side, image_path, load_rgb, to_array


class DualReader:
    def __init__(self, model_dir: str | Path):
        import easyocr

        kw = dict(
            gpu=False,
            model_storage_directory=str(model_dir),
            user_network_directory=str(Path(model_dir) / "user_network"),
            verbose=False,
        )
        self.bn = easyocr.Reader(["bn", "en"], **kw)
        self.en = easyocr.Reader(["en"], detector=False, **kw)

    def read(self, rgb):
        import cv2

        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, f = self.bn.detect(rgb)
        h, f = h[0], f[0]
        if not h and not f:
            return []
        a = self.bn.recognize(grey, h, f, detail=1, paragraph=False)
        b = self.en.recognize(grey, h, f, detail=1, paragraph=False)
        en_by_box = {_box_key(box): (txt, conf) for box, txt, conf in b}
        out = []
        for box, txt, conf in a:
            et, ec = en_by_box.get(_box_key(box), ("", 0.0))
            out.append((box, txt, float(conf), et, float(ec)))
        return out


def _box_key(box) -> tuple:
    return tuple(tuple(int(round(float(v))) for v in pt) for pt in box)


def ocr_image(reader: DualReader, path: str | Path, max_side: int) -> dict:
    img = load_rgb(path)
    orig_w, orig_h = img.size
    small, scale = downscale_max_side(img, max_side)
    t0 = time.perf_counter()
    raw = reader.read(to_array(small))
    elapsed = time.perf_counter() - t0
    dets = []
    for box, bt, bc, et, ec in raw:
        pts = [[round(float(x) / scale, 1), round(float(y) / scale, 1)] for x, y in box]
        dets.append({"box": pts, "bn_text": bt, "bn_conf": round(bc, 4), "en_text": et, "en_conf": round(ec, 4)})
    return {"width": orig_w, "height": orig_h, "ocr_scale": round(scale, 4), "seconds": round(elapsed, 3), "detections": dets}


def load_cache(cache_file: str | Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    p = Path(cache_file)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # partially written line (run in progress / interrupted)
                    print(f"[ocr] skipping incomplete cache line {n} (will be re-processed)", flush=True)
                    continue
                out[str(rec["image_id"])] = rec
    return out


def load_all_caches(cache_file: str | Path) -> dict[str, dict]:
    """Merge the main cache with any shard caches next to it (ocr_raw.shard*.jsonl)."""
    p = Path(cache_file)
    out = load_cache(p)
    for shard in sorted(p.parent.glob(f"{p.stem}.shard*{p.suffix}")):
        out.update(load_cache(shard))
    return out


def _ensure_trailing_newline(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            last = f.read(1)
        if last != b"\n":
            with open(path, "ab") as f:
                f.write(b"\n")


def run_ocr(image_ids, images_dir, cache_file, model_dir, max_side, log_every: int = 25,
            shard: int = 0, n_shards: int = 1) -> None:
    """OCR every image not yet cached (main + shard caches); append results as they are produced.

    With n_shards > 1, this process handles images todo[shard::n_shards] and writes to
    <cache>.shard<k>.jsonl, so several processes can run in parallel without sharing a file.
    """
    done = load_all_caches(cache_file)
    todo = [str(i) for i in image_ids if str(i) not in done][shard::n_shards]
    out_file = Path(cache_file)
    if n_shards > 1:
        out_file = out_file.with_name(f"{out_file.stem}.shard{shard}{out_file.suffix}")
    print(f"[ocr] {len(done)} cached, {len(todo)} to process (shard {shard}/{n_shards}) -> {out_file.name}", flush=True)
    if not todo:
        return
    reader = DualReader(model_dir)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    _ensure_trailing_newline(out_file)
    t_start = time.perf_counter()
    with open(out_file, "a", encoding="utf-8") as f:
        for n, iid in enumerate(todo, 1):
            p = image_path(images_dir, iid)
            try:
                rec = ocr_image(reader, p, max_side)
                rec["error"] = None
            except Exception as e:  # recorded, never silently dropped
                rec = {"detections": [], "error": f"{type(e).__name__}: {e}"}
            rec = {"image_id": iid, "file": p.name, **rec}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % log_every == 0 or n == len(todo):
                el = time.perf_counter() - t_start
                print(f"[ocr] {n}/{len(todo)}  {el/n:.2f}s/img  eta {el/n*(len(todo)-n)/60:.1f} min", flush=True)
