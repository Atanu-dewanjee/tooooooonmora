"""Turn raw dual-recogniser OCR detections into model-ready meme text.

Steps (all deterministic, label-free, so no train/test leakage):
  1. choose_reading  - pick the Bangla+English or English-only reading for each box
  2. keep_detection  - drop low-confidence / symbol-only boxes (artwork noise)
  3. reading_order   - group boxes into lines (top->bottom), left->right within a line
  4. normalize_text  - Unicode NFC + whitespace cleanup; emojis/punctuation preserved

Encoder-specific preprocessing (e.g. BanglaBERT's normaliser, tokenisation) is applied
later inside each text-encoder wrapper, not here.
"""
from __future__ import annotations

import re
import statistics
import unicodedata

BANGLA_DIGITS = set(chr(c) for c in range(0x09E6, 0x09F0))
_ws = re.compile(r"\s+")


def is_bangla_letter(ch: str) -> bool:
    return "ঀ" <= ch <= "৿" and ch not in BANGLA_DIGITS


def is_latin_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def count_letters(text: str) -> tuple[int, int]:
    """(bangla letters, latin letters)."""
    bn = sum(is_bangla_letter(c) for c in text)
    la = sum(is_latin_letter(c) for c in text)
    return bn, la


def script_of(text: str) -> str:
    """'bangla', 'latin', 'mixed' (>=20% minority script) or 'none'."""
    bn, la = count_letters(text)
    tot = bn + la
    if tot == 0:
        return "none"
    minority = min(bn, la) / tot
    if minority >= 0.2:
        return "mixed"
    return "bangla" if bn > la else "latin"


def choose_reading(det: dict) -> tuple[str, float, str]:
    """Return (text, confidence, source) for one detection.

    Rule: if the joint bn+en reading contains no Bangla letters, the box is Latin text and
    the English-only recogniser is used (it is far more accurate on Latin script).
    Otherwise the reading with higher confidence is used.
    """
    bt, bc = det.get("bn_text", ""), det.get("bn_conf", 0.0)
    et, ec = det.get("en_text", ""), det.get("en_conf", 0.0)
    bn_letters, _ = count_letters(bt)
    if bn_letters == 0 and et.strip():
        return et, ec, "en"
    if ec > bc and et.strip():
        return et, ec, "en"
    return bt, bc, "bn"


def keep_detection(text: str, conf: float, min_conf: float, min_letters: int) -> bool:
    bn, la = count_letters(text)
    return conf >= min_conf and (bn + la) >= min_letters


def reading_order(items: list[dict]) -> list[list[dict]]:
    """Group boxes into lines. items need 'box' (4 points). Returns list of lines."""
    if not items:
        return []
    for it in items:
        ys = [p[1] for p in it["box"]]
        xs = [p[0] for p in it["box"]]
        it["_cy"], it["_h"], it["_x"] = (min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs)
    items = sorted(items, key=lambda d: d["_cy"])
    lines: list[list[dict]] = []
    for it in items:
        if lines:
            line = lines[-1]
            cy = statistics.mean(d["_cy"] for d in line)
            h = statistics.median([d["_h"] for d in line] + [it["_h"]])
            if abs(it["_cy"] - cy) <= 0.5 * h:
                line.append(it)
                continue
        lines.append([it])
    return [sorted(line, key=lambda d: d["_x"]) for line in lines]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return _ws.sub(" ", text).strip()


def process_record(rec: dict, min_conf_bn: float, min_conf_en: float, min_letters: int) -> dict:
    """Build text fields and OCR quality stats for one cached OCR record.

    Separate confidence thresholds per recogniser: the Bangla+English model reports
    systematically lower confidences than the English model even for clearly printed,
    partially-correct Bangla captions (e.g. image 159), so one shared threshold is not
    appropriate. Thresholds are chosen by scripts/tune_ocr_filter.py on the TRAIN split only.
    """
    chosen, kept = [], []
    for d in rec.get("detections", []):
        text, conf, src = choose_reading(d)
        text = normalize_text(text)
        item = {"box": d["box"], "text": text, "conf": conf, "src": src}
        chosen.append(item)
        if keep_detection(text, conf, min_conf_bn if src == "bn" else min_conf_en, min_letters):
            kept.append(dict(item))

    def join(items):
        return normalize_text(" ".join(" ".join(d["text"] for d in line) for line in reading_order(items)))

    text = join(kept)
    return {
        "text": text,
        "text_all": join([dict(c) for c in chosen]),
        "has_text": bool(text),
        "ocr_script": script_of(text),
        "ocr_n_detections": len(chosen),
        "ocr_n_kept": len(kept),
        "ocr_mean_conf": round(statistics.mean(d["conf"] for d in kept), 4) if kept else None,
        "ocr_n_en_reading": sum(d["src"] == "en" for d in kept),
        "ocr_error": rec.get("error"),
        "text_boxes": [d["box"] for d in kept],  # for text-region occlusion (robustness stage)
    }
