"""Stage 3 tests (offline: no model downloads). Synthetic features + fake encoders."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.comparison import compare_encoders  # noqa: E402
from toonsense.config import load_config  # noqa: E402
from toonsense.data import assert_no_test, text_hash  # noqa: E402
from toonsense.encoders import IMAGE_ENCODERS, TEXT_ENCODERS  # noqa: E402
from toonsense.encoders.image import ImageEncoder  # noqa: E402
from toonsense.encoders.text import TextEncoder, mean_pool  # noqa: E402
from toonsense.features import extract, load_cached, save_cached  # noqa: E402
from toonsense.metrics import classification_metrics  # noqa: E402
from toonsense.probe import cv_folds, run_cv, run_holdout, select_C  # noqa: E402
from toonsense.splits import make_splits  # noqa: E402

CFG = load_config()


# ---------- registries ----------
def test_registries_meet_brief():
    assert len(TEXT_ENCODERS) >= 5 and len(IMAGE_ENCODERS) >= 5
    assert {"xlmr_base", "xlmr_large", "mbert", "banglabert"} <= set(TEXT_ENCODERS)
    assert {"labse", "me5_base"} & set(TEXT_ENCODERS)
    assert {"clip_b32", "clip_b16", "clip_l14", "dinov2_base", "resnet50"} <= set(IMAGE_ENCODERS)


# ---------- metrics ----------
def test_metrics_macro_counts_absent_class_as_zero():
    m = classification_metrics([0, 0, 1, 1], [0, 0, 1, 1], n_classes=3)
    assert m["accuracy"] == 1.0 and abs(m["f1"] - 2 / 3) < 1e-9  # class 2 never present -> F1 0


# ---------- text encoder helpers ----------
def test_mean_pool_ignores_padding():
    import torch

    h = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    m = torch.tensor([[1, 1, 0]])
    assert torch.allclose(mean_pool(h, m), torch.tensor([[2.0, 2.0]]))


def test_text_prepare_prefix_and_normalizer():
    e5 = TextEncoder("me5_base", TEXT_ENCODERS["me5_base"])
    assert e5.prepare(["hello", ""]) == ["query: hello", "query: "]
    bb = TextEncoder("banglabert", TEXT_ENCODERS["banglabert"])
    assert bb.normalizer_name  # official or recorded NFKC fallback
    assert bb.prepare(["ﬁ"])[0] in ("fi", "ﬁ")  # NFKC folds ligature (fallback) - official may differ


# ---------- image preprocessing: no centre crop ----------
def test_image_preprocess_keeps_borders():
    enc = ImageEncoder("resnet50", IMAGE_ENCODERS["resnet50"])
    enc.device = "cpu"
    img = Image.new("RGB", (100, 300), (0, 0, 0))
    img.paste((255, 0, 0), (0, 0, 100, 30))  # red caption band at the very top
    x = enc.preprocess([img])
    assert tuple(x.shape) == (1, 3, 224, 224)
    red_norm = (1.0 - enc.mean[0]) / enc.std[0]
    top_row_center = x[0, 0, 1, 112].item()
    assert abs(top_row_center - red_norm) < 0.05  # top band survives (a centre crop would cut it)
    white_r = (1.0 - enc.mean[0]) / enc.std[0]
    assert abs(x[0, 0, 112, 0].item() - white_r) < 0.05  # side padding is white


# ---------- feature cache ----------
def test_cache_roundtrip_and_invalidation(tmp_path):
    ids, X = [3, 1, 2], np.random.rand(3, 4).astype(np.float32)
    save_cached(tmp_path, "text", "enc", ids, X, {"input_fingerprint": "abc"})
    got = load_cached(tmp_path, "text", "enc", ids, "abc")
    assert got is not None and np.allclose(got[0], X)
    assert load_cached(tmp_path, "text", "enc", ids, "changed") is None
    assert load_cached(tmp_path, "text", "enc", [1, 2, 3], "abc") is None


def test_text_hash_changes_with_text():
    assert text_hash([1, 2], ["a", "b"]) != text_hash([1, 2], ["a", "c"])


class FakeEncoder:
    name, device = "fake", "cpu"

    def load(self):
        return self

    def encode(self, batch):
        return np.array([[len(b), 1.0] for b in batch], dtype=np.float32)


def test_extract_batches_and_timing():
    X, t = extract(FakeEncoder(), [1, 2, 3, 4, 5], lambda ch: ["x" * i for i in ch], batch_size=2)
    assert X.shape == (5, 2) and X[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert t["inference_ms_per_sample"] >= 0 and t["batch_size"] == 2


# ---------- probe + comparison on synthetic data ----------
@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"image_id": np.arange(n)})
    for task, spec in CFG["tasks"].items():
        k = len(spec["classes"])
        y = rng.integers(0, k, n)
        df[f"y_{task}"] = y
        df[spec["column"]] = np.array(spec["classes"])[y]
    cfg = copy.deepcopy(CFG)
    cfg["splits"]["cv_seeds"] = [42, 43]
    s = make_splits(df, [s["column"] for s in cfg["tasks"].values()], 0.2, 0.1, 5, [42, 43], 42)
    df = df.merge(s, on="image_id")
    Y = np.stack([df[f"y_{t}"].to_numpy() for t in cfg["tasks"]], 1).astype(float)

    def feats(signal):
        X = rng.normal(size=(n, 16))
        X[:, :Y.shape[1]] += signal * Y
        X[(df["split"] == "test").to_numpy()] = np.nan  # any use of test rows would crash the probe
        return X

    return df, cfg, feats


def test_probe_never_touches_test(synth):
    df, cfg, feats = synth
    X = feats(3.0)
    labels = {t: df[f"y_{t}"].to_numpy() for t in cfg["tasks"]}
    K = {t: len(s["classes"]) for t, s in cfg["tasks"].items()}
    cv = run_cv(X, labels, K, df, cfg["splits"]["cv_seeds"], (0.1,))
    # ran without NaN errors -> test rows were never used; and the signal is learned (chance ~0.2-0.5)
    assert len(cv) == 5 * 2 * 5 and cv["f1"].mean() > 0.65
    ho, _ = run_holdout(X, labels, K, df, select_C(cv), 42)
    assert (ho["n_eval"] == (df["split"] == "val").sum()).all()
    for _, _, tr, ev in cv_folds(df, [42]):
        assert len(set(tr) & set(ev)) == 0
    with pytest.raises(AssertionError):
        assert_no_test(df, np.flatnonzero(df["split"] == "test"))


def test_compare_encoders_ranks_by_signal(synth, tmp_path):
    df, cfg, feats = synth
    signals = {"weak": 0.0, "mid": 0.5, "strong": 1.5, "strongest": 3.0}
    F = {k: feats(v) for k, v in signals.items()}
    metas = {k: {"model_id": k, "timing": {"encode_seconds": 1.0, "inference_ms_per_sample": 2.0}} for k in F}
    sel = compare_encoders("text", F, metas, df, cfg, tmp_path, protocol="cv", top_k=3, C_grid=(0.1, 1.0))
    assert sel["selected"] == ["strongest", "strong", "mid"]
    r = pd.read_csv(tmp_path / "ranking.csv")
    assert r["cv_f1_mean"].is_monotonic_decreasing and r.loc[r.encoder == "weak", "rank"].item() == 4
    assert r.loc[0, "cv_f1_mean"] > sel["majority_baseline_cv_f1"]
    for f in ["cv_runs.csv", "cv_summary_per_task.csv", "holdout_val_per_task.csv", "baselines_cv_per_task.csv",
              "table_cv_macro_f1.csv", "top3.json", "config.json", "figures/ranking.png", "figures/ranking.pdf",
              "figures/task_heatmap.png", "heads/strongest__overall.joblib"]:
        assert (tmp_path / f).exists(), f
    assert json.loads((tmp_path / "top3.json").read_text())["protocol"] == "cv"
