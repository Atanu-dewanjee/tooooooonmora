"""Stage 2 tests: label cleaning, image preprocessing, OCR text post-processing, splits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config  # noqa: E402
from toonsense.image_prep import image_path, load_rgb, pad_to_square, square_resize  # noqa: E402
from toonsense.labels import clean_annotations, language_group, load_annotations, normalize_language_tag  # noqa: E402
from toonsense.splits import iterative_stratification, make_splits, strat_matrix  # noqa: E402
from toonsense.text_prep import choose_reading, keep_detection, normalize_text, process_record, reading_order, script_of  # noqa: E402

CFG = load_config()


@pytest.fixture(scope="module")
def clean():
    df, changes = clean_annotations(load_annotations(CFG), CFG)
    return df, changes


# ---------- labels ----------
def test_sarcasm_variants_mapped(clean):
    df, changes = clean
    assert set(df["Sarcastic"]) == {"Not Sarcastic", "Little Sarcastic", "Very Sarcastic"}
    sar = changes[changes["column"] == "Sarcastic"]
    assert len(sar) == 6  # LIttle x3, little x1, Light x1, 'Sarcastic' x1 (Stage 1 counts)
    assert set(sar["after"]) == {"Little Sarcastic"}


def test_all_labels_valid_and_encoded(clean):
    df, _ = clean
    assert len(df) == 1278 and df["image_id"].is_unique
    for task, spec in CFG["tasks"].items():
        assert df[f"y_{task}"].between(0, len(spec["classes"]) - 1).all()
        # encoding round-trips
        assert (df[f"y_{task}"].map(dict(enumerate(spec["classes"]))) == df[spec["column"]]).all()


def test_unexpected_label_raises():
    df = load_annotations(CFG).head(3).copy()
    df.loc[0, "Humour"] = "Hilarious"
    with pytest.raises(ValueError):
        clean_annotations(df, CFG)


def test_original_file_not_modified(clean):
    raw = pd.read_excel(CFG["paths"]["annotations"])
    assert "LIttle Sarcastic" in set(raw["Sarcastic"])  # cleaning happens in memory only


def test_language_tags():
    assert normalize_language_tag("Bangla,English") == "Bangla, English"
    assert normalize_language_tag(float("nan")) == "Unspecified"
    assert language_group("Bangla") == "Bangla"
    assert language_group("Bangla, English") == "Code-mixed (Bangla+English)"
    assert language_group("Banglish, English") == "Banglish/Romanized"


# ---------- images ----------
def test_every_annotation_has_image(clean):
    df, _ = clean
    for iid in df["image_id"]:
        assert image_path(CFG["paths"]["images"], iid).exists()


def test_pad_to_square_preserves_content():
    img = Image.new("RGB", (300, 100), (10, 20, 30))
    sq = pad_to_square(img)
    assert sq.size == (300, 300)
    arr = np.asarray(sq)
    assert (arr[100:200, :, :] == [10, 20, 30]).all()  # full original present, nothing cropped
    assert (arr[:100] == 255).all() and (arr[200:] == 255).all()
    assert square_resize(img, 224).size == (224, 224)


def test_rgba_composited_on_white(tmp_path):
    p = tmp_path / "t.png"
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(p)
    assert np.asarray(load_rgb(p)).min() == 255


# ---------- OCR text post-processing ----------
def test_choose_reading_rules():
    # Latin box garbled by joint model -> English reading
    assert choose_reading({"bn_text": "Dad", "bn_conf": 0.76, "en_text": "bad", "en_conf": 0.6})[0] == "bad"
    # Latin with stray Bangla digit counts as no Bangla letters -> English
    assert choose_reading({"bn_text": "KN৫", "bn_conf": 0.61, "en_text": "KiNG", "en_conf": 0.58})[0] == "KiNG"
    # Bangla box -> Bangla reading when more confident
    t = choose_reading({"bn_text": "ধুর বাল!", "bn_conf": 0.71, "en_text": "JAIaT!", "en_conf": 0.04})
    assert t[0] == "ধুর বাল!" and t[2] == "bn"


def test_keep_detection():
    assert not keep_detection("><", 0.9, 0.3, 2)       # symbols only
    assert not keep_detection("hello", 0.1, 0.3, 2)    # low confidence
    assert keep_detection("অ্যাহ", 0.5, 0.3, 2)


def test_reading_order_lines():
    def box(x, y, w=50, h=20):
        return {"box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "text": f"{x},{y}"}
    lines = reading_order([box(200, 102), box(10, 100), box(10, 200)])
    assert [[d["text"] for d in ln] for ln in lines] == [["10,100", "200,102"], ["10,200"]]


def test_normalize_and_script():
    assert normalize_text("  a \n b  😂 ") == "a b 😂"  # emoji kept
    assert script_of("বাইকারদের আমরা") == "bangla"
    assert script_of("When you are") == "latin"
    assert script_of("বাইকার bike rider") == "mixed"
    assert script_of("123 !!") == "none"


def test_process_record_empty_and_filtered():
    rec = {"detections": [
        {"box": [[0, 0], [10, 0], [10, 10], [0, 10]], "bn_text": "><", "bn_conf": 0.0, "en_text": "2 <", "en_conf": 0.4},
        {"box": [[0, 50], [10, 50], [10, 60], [0, 60]], "bn_text": "Dad", "bn_conf": 0.7, "en_text": "bad day", "en_conf": 0.9},
    ]}
    r = process_record(rec, 0.3, 0.3, 2)
    assert r["text"] == "bad day" and r["ocr_n_kept"] == 1 and r["ocr_n_detections"] == 2
    assert "2 <" in r["text_all"]
    assert process_record({"detections": []}, 0.3, 0.3, 2)["has_text"] is False


def test_per_script_thresholds():
    # Real readings from image 159: clear Bangla caption but low bn confidence.
    rec = {"detections": [
        {"box": [[0, 0], [10, 0], [10, 10], [0, 10]], "bn_text": "স্টরুজিযজ্খেল দেখেহি", "bn_conf": 0.26,
         "en_text": "5kGiGreai", "en_conf": 0.03},
        {"box": [[0, 50], [10, 50], [10, 60], [0, 60]], "bn_text": "Iope", "bn_conf": 0.31,
         "en_text": "hope", "en_conf": 0.25},
    ]}
    r = process_record(rec, 0.10, 0.30, 2)
    assert r["text"] == "স্টরুজিযজ্খেল দেখেহি"   # Bangla kept at the lower bn threshold
    assert "hope" not in r["text"]                # English reading below the en threshold
    assert process_record(rec, 0.30, 0.30, 2)["has_text"] is False


# ---------- splits ----------
def test_iterative_stratification_deterministic():
    rng = np.random.default_rng(0)
    Y = np.eye(4, dtype=np.int64)[rng.integers(0, 4, 200)]
    a1 = iterative_stratification(Y, [0.7, 0.1, 0.2], 1)
    a2 = iterative_stratification(Y, [0.7, 0.1, 0.2], 1)
    assert (a1 == a2).all() and set(a1) == {0, 1, 2}


@pytest.fixture(scope="module")
def splits(clean):
    df, _ = clean
    sp = CFG["splits"]
    cols = [s["column"] for s in CFG["tasks"].values()] + ["language_group", "Type"]
    return df, make_splits(df, cols, sp["test_size"], sp["val_size"], sp["cv_folds"], sp["cv_seeds"], CFG["seed"])


def test_split_sizes_and_disjoint(splits):
    df, s = splits
    assert len(s) == len(df) and s["image_id"].is_unique
    counts = s["split"].value_counts(normalize=True)
    assert abs(counts["test"] - 0.20) < 0.01 and abs(counts["val"] - 0.10) < 0.01


def test_every_class_in_every_split(splits):
    df, s = splits
    m = df.merge(s, on="image_id")
    for spec in CFG["tasks"].values():
        ct = pd.crosstab(m[spec["column"]], m["split"])
        assert (ct > 0).all().all(), f"{spec['column']} has a class missing from a split:\n{ct}"


def test_cv_folds_only_on_dev(splits):
    _, s = splits
    for seed in CFG["splits"]["cv_seeds"]:
        col = f"cv_fold_s{seed}"
        assert (s.loc[s["split"] == "test", col] == -1).all()
        dev = s.loc[s["split"] != "test", col]
        assert set(dev) == set(range(CFG["splits"]["cv_folds"]))
        sizes = dev.value_counts()
        assert sizes.max() - sizes.min() <= 5
    # different seeds give different fold assignments
    assert not (s["cv_fold_s42"] == s["cv_fold_s43"]).all()


def test_splits_reproducible(clean):
    df, _ = clean
    cols = [s["column"] for s in CFG["tasks"].values()]
    a = make_splits(df, cols, 0.2, 0.1, 5, [1], 42)
    b = make_splits(df, cols, 0.2, 0.1, 5, [1], 42)
    pd.testing.assert_frame_equal(a, b)
