"""Stage 8 tests (offline): perturbations, final model + faithfulness of the differentiable path,
robustness metrics, explainability (IG completeness, Grad-CAM), error categories, augmentation, summary."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.augment import augmented_training_arrays, romanized_copies  # noqa: E402
from toonsense.config import load_config  # noqa: E402
from toonsense.error_analysis import build_error_table, category_counts  # noqa: E402
from toonsense.evaluation import bootstrap_ci  # noqa: E402
from toonsense.explain import (aggregate_words, cam_to_original, grad_cam, integrated_gradients_text,  # noqa: E402
                               render_explanation, select_examples, text_region_mass)
from toonsense.final_model import FinalModel, FinalTaskModel  # noqa: E402
from toonsense.fusion import NotDifferentiable  # noqa: E402
from toonsense.metrics import classification_metrics  # noqa: E402
from toonsense.perturb_image import IMAGE_PERTURBATIONS, perturb_image  # noqa: E402
from toonsense.perturb_text import TEXT_PERTURBATIONS, has_bangla, perturb_text, transliterate  # noqa: E402
from toonsense.robustness import evaluate_conditions  # noqa: E402
from toonsense.splits import make_splits  # noqa: E402
from toonsense.summary import build_summary  # noqa: E402

CFG = load_config()
FAST = {"hidden": 16, "lr": 0.01, "weight_decay": 0.01, "max_epochs": 20, "patience": 5, "batch_size": 32}
BN = "বাইকারদের আমরা যেভাবে দেখি ট্রাফিক পুলিশ যেভাবে দেখে"


# ---------- text perturbations ----------
@pytest.mark.parametrize("ptype", TEXT_PERTURBATIONS)
def test_text_perturbation_deterministic_and_empty_safe(ptype):
    assert perturb_text(BN, ptype, 2, 7) == perturb_text(BN, ptype, 2, 7)
    assert perturb_text("", ptype, 3, 7) == ""


def test_transliteration_full_removes_bangla():
    out = transliterate(BN, 1.0, np.random.default_rng(0))
    assert not has_bangla(out) and out.isascii()
    assert perturb_text(BN, "transliteration", 1, 4) != perturb_text(BN, "transliteration", 3, 4)


def test_code_mixing_and_emoji():
    assert "money" in perturb_text("আমি টাকা চাই", "code_mixing", 3, 1)
    assert "টাকা" in perturb_text("I need money", "code_mixing", 3, 1)
    e = perturb_text("hello world 😂", "emoji", 1, 1)
    assert e.startswith("hello world") and e != "hello world 😂"


# ---------- image perturbations ----------
@pytest.mark.parametrize("ptype", IMAGE_PERTURBATIONS)
def test_image_perturbations(ptype):
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    boxes = [[[10, 10], [80, 10], [80, 30], [10, 30]]]
    a, b = perturb_image(img, ptype, 3, 5, boxes), perturb_image(img, ptype, 3, 5, boxes)
    assert np.array_equal(np.asarray(a), np.asarray(b))  # deterministic
    assert not np.array_equal(np.asarray(a.resize(img.size)), np.asarray(img))  # actually perturbed
    if ptype == "crop":
        assert abs(a.size[0] * a.size[1] / (160 * 120) - 0.65) < 0.05
    if ptype == "text_occlusion":
        assert np.asarray(a)[15:25, 20:70].max() == 0
        assert np.array_equal(np.asarray(perturb_image(img, ptype, 3, 5, [])), np.asarray(img))  # no boxes: no-op


# ---------- final model ----------
@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(3)
    n = 220
    df = pd.DataFrame({"image_id": np.arange(n), "language_group": rng.choice(["Bangla", "English"], n),
                       "text": [BN if i % 2 else "plain english text" for i in range(n)]})
    for task, spec in CFG["tasks"].items():
        df[f"y_{task}"] = rng.integers(0, len(spec["classes"]), n)
        df[spec["column"]] = np.array(spec["classes"])[df[f"y_{task}"]]
    s = make_splits(df, [s["column"] for s in CFG["tasks"].values()], 0.2, 0.1, 5, [42], 42)
    df = df.merge(s, on="image_id")
    Y = np.stack([df[f"y_{t}"] for t in CFG["tasks"]], 1)
    Xt = rng.normal(size=(n, 12))
    Xt[:, :5] += 2 * np.eye(5)[Y[:, 4]]  # text carries 'overall'
    Xv = rng.normal(size=(n, 10))
    Xv[:, :2] += 2 * np.eye(2)[Y[:, 3]]  # image carries 'motivational'
    labels = {t: df[f"y_{t}"].to_numpy() for t in CFG["tasks"]}
    K = {t: len(s["classes"]) for t, s in CFG["tasks"].items()}
    return df, Xt.astype(np.float32), Xv.astype(np.float32), labels, K


def _cfg(fusion, clf):
    hp_f = {"C": 0.1} if fusion in ("concat_lr", "late") else {"dropout": 0.2}
    hp_c = {"C": 0.1} if clf == "logreg" else ({"dropout": 0.2} if clf == "mlp" else {"n_estimators": 20})
    return {"text_encoder": "t", "image_encoder": "v", "fusion": fusion, "classifier": clf,
            "fusion_hyperparameters_per_task": {t: hp_f for t in CFG["tasks"]},
            "classifier_hyperparameters_per_task": {t: hp_c for t in CFG["tasks"]}}


@pytest.mark.parametrize("fusion,clf", [("concat_lr", "logreg"), ("late", "logreg"), ("gmu", "logreg"),
                                        ("bilinear", "mlp"), ("concat_mlp", "mlp"), ("late", "mlp")])
def test_torch_path_is_faithful(synth, fusion, clf):
    import torch

    df, Xt, Xv, labels, K = synth
    m = FinalModel(_cfg(fusion, clf), K, 0, FAST).fit(Xt, Xv, labels, df)
    assert m.n_train == (df["split"] != "test").sum() and m.differentiable
    for task in ["overall", "motivational"]:
        p_np = m.predict_proba(task, Xt[:20], Xv[:20])
        p_t = m.tasks[task].torch_proba(torch.tensor(Xt[:20]), torch.tensor(Xv[:20])).detach().numpy()
        assert np.allclose(p_np, p_t, atol=1e-4), f"{fusion}/{clf}/{task}"


def test_final_model_refuses_test_rows_and_flags_nondifferentiable(synth):
    df, Xt, Xv, labels, K = synth
    with pytest.raises(AssertionError):
        FinalModel(_cfg("concat_lr", "logreg"), K).fit(Xt, Xv, labels, df, rows=np.arange(len(df)))
    m = FinalModel(_cfg("concat_lr", "rf"), K).fit(Xt, Xv, labels, df)
    assert not m.differentiable
    import torch

    with pytest.raises(NotDifferentiable):
        m.tasks["overall"].torch_proba(torch.tensor(Xt[:2]), torch.tensor(Xv[:2]))


# ---------- robustness ----------
def test_evaluate_conditions_identities(synth):
    df, Xt, Xv, labels, K = synth
    m = FinalModel(_cfg("concat_lr", "logreg"), K).fit(Xt, Xv, labels, df)
    te = (df["split"] == "test").to_numpy()
    lt = {t: y[te] for t, y in labels.items()}
    same_t = {("transliteration", 1): Xt[te]}
    noisy_v = {("blur", 1): Xv[te] + np.random.default_rng(0).normal(scale=3, size=Xv[te].shape).astype(np.float32)}
    chg_t = {("transliteration", 1): np.zeros(te.sum(), bool)}
    chg_v = {("blur", 1): np.ones(te.sum(), bool)}
    long, grp = evaluate_conditions(m, lt, K, Xt[te], Xv[te], same_t, noisy_v, chg_t, chg_v,
                                    df.loc[te, "language_group"].to_numpy())
    c1 = long[long["condition"].str.startswith("1_")]
    assert (c1["abs_drop_f1"] == 0).all() and (c1["flip_rate"] == 0).all()
    c2 = long[long["condition"].str.startswith("2_")]
    assert (c2["flip_rate"] == 0).all()  # unchanged features -> no flips
    assert set(long["condition"]) == {"1_orig_text+orig_image", "2_pert_text+orig_image", "3_orig_text+pert_image",
                                      "4_pert_text+pert_image"}
    assert len(grp) == 2 * len(long)


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    p = np.where(rng.random(200) < 0.7, y, rng.integers(0, 3, 200))
    ci = bootstrap_ci(y, p, 3, n_boot=300)
    f1 = classification_metrics(y, p, 3)["f1"]
    assert ci["f1_ci_low"] <= f1 <= ci["f1_ci_high"]


# ---------- explainability ----------
class FakeTok:
    pad_token_id = 0

    def __call__(self, batch, **kw):
        import torch

        s = batch[0]
        ids = [1] + [2 + (ord(ch) % 50) for ch in s] + [1]
        offs = [(0, 0)] + [(i, i + 1) for i in range(len(s))] + [(0, 0)]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "special_tokens_mask": torch.tensor([[1] + [0] * len(s) + [1]]),
                "offset_mapping": torch.tensor([offs])}


class FakeTextEnc:
    def __init__(self, dim):
        import torch

        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(60, dim)
        self.proj = torch.nn.Linear(dim, dim)
        self.tokenizer = FakeTok()

    def tokenize(self, texts):
        return texts, self.tokenizer(texts)

    def word_embeddings(self, ids):
        return self.emb(ids)

    def features_from_embeds(self, E, mask):
        import torch

        return torch.tanh(self.proj(E)).mean(1)


def test_integrated_gradients_completeness(synth):
    df, Xt, Xv, labels, K = synth
    tm = FinalTaskModel("concat_lr", {"C": 1.0}, "logreg", {"C": 1.0}, 5).fit(Xt, Xv, labels["overall"])
    r = integrated_gradients_text(FakeTextEnc(12), tm, "ab cd", Xv[0], target=2, steps=64)
    assert [w for w, _ in r["words"]] == ["ab", "cd"]
    gap = r["p_target"] - r["p_baseline"]
    assert abs(r["ig_delta"]) <= 0.05 * max(abs(gap), 1e-3) + 1e-4  # completeness holds


def test_aggregate_words():
    words = aggregate_words("ab cd", [(0, 0), (0, 1), (1, 2), (3, 5), (0, 0)], [1, 0, 0, 0, 1],
                            np.array([9.0, 1.0, 2.0, 4.0, 9.0]))
    assert words == [("ab", 3.0), ("cd", 4.0)]


class FakeImgEnc:
    def __init__(self, dim):
        import torch

        torch.manual_seed(0)
        self.conv = torch.nn.Conv2d(3, dim, 8, stride=8)

    def preprocess(self, imgs):
        import torch

        a = np.stack([np.asarray(im.resize((56, 56)), dtype=np.float32) / 255 for im in imgs])
        return torch.tensor(a).permute(0, 3, 1, 2)

    def forward_with_activations(self, x):
        act = self.conv(x)
        return act.mean((2, 3)), act, (lambda t: t)


class FakeViTEnc(FakeImgEnc):
    """ViT-like: tokens [CLS, patches]; features come from a CLS updated by attending to the patches,
    so a reshape of the patch tokens is NOT on the gradient path (the real CLIP/DINOv2 situation)."""

    def forward_with_activations(self, x):
        import torch

        p = self.conv(x).flatten(2).transpose(1, 2)                      # (B, 49, C)
        src = torch.cat([p.mean(1, keepdim=True) * 0, p], dim=1)          # hidden_states[-2]: (B, 50, C)
        att = torch.softmax(src[:, 1:] @ src[:, 1:].mean(1, keepdim=True).transpose(1, 2), dim=1)
        cls = src[:, 0] + (att * src[:, 1:]).sum(1)                       # last block -> CLS

        def to_grid(t):
            tok = t[:, 1:]
            return tok.transpose(1, 2).reshape(tok.shape[0], tok.shape[2], 7, 7)

        return cls, src, to_grid


@pytest.mark.parametrize("enc_cls", [FakeImgEnc, FakeViTEnc])
@pytest.mark.parametrize("plus", [False, True])
def test_grad_cam_shapes(synth, plus, enc_cls):
    df, Xt, Xv, labels, K = synth
    tm = FinalTaskModel("concat_lr", {"C": 1.0}, "logreg", {"C": 1.0}, 2).fit(Xt, Xv, labels["motivational"])
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (80, 120, 3), dtype=np.uint8))
    cam = grad_cam(enc_cls(10), tm, img, Xt[0], target=1, plus=plus)
    assert cam.shape == (7, 7) and cam.min() >= 0 and cam.max() <= 1
    co = cam_to_original(cam, img.size)
    assert co.shape == (80, 120)
    mass, area = text_region_mass(np.ones((80, 120)), [[[0, 0], [60, 0], [60, 40], [0, 40]]])
    assert abs(area - 0.25) < 0.01 and abs(mass - 0.25) < 0.01


def test_render_explanation_gradcam_and_pp(tmp_path):
    img = Image.fromarray(np.full((60, 90, 3), 200, dtype=np.uint8))
    cam = np.random.default_rng(0).random((60, 90))
    out = tmp_path / "ex"
    render_explanation(img, [("Grad-CAM", cam), ("Grad-CAM++", cam[::-1])], [("ab", 0.2), ("cd", -0.1)], "t", out, "n")
    assert out.with_suffix(".png").exists() and out.with_suffix(".pdf").exists()
    render_explanation(img, [("occlusion 7x7", cam)], [], "t", tmp_path / "ex2", "n")  # single panel, no text
    assert (tmp_path / "ex2.png").exists()


def test_select_examples():
    p = pd.DataFrame({"task": ["a"] * 6, "correct": [1, 1, 1, 0, 0, 0], "confidence": [.9, .8, .7, .95, .6, .5]})
    p["correct"] = p["correct"].astype(bool)
    s = select_examples(p, 2, 1)
    assert s["confidence"].tolist() == [.9, .8, .95]


# ---------- error analysis ----------
def test_error_categories():
    base = dict(task="overall", true=0, pred=1, correct=False)
    pred = pd.DataFrame([{**base, "image_id": i} for i in range(5)] + [{**base, "image_id": 5, "pred": 0, "correct": True}])
    tcorr = [True, True, False, True, False, True]
    vcorr = [True, True, True, False, False, True]
    pt = pred.assign(correct=tcorr)
    pv = pred.assign(correct=vcorr)
    dft = pd.DataFrame({"image_id": range(6), "language_group": ["Bangla"] * 6, "language_tag": ["Bangla"] * 6,
                        "Type": "cartoon", "ocr_script": "bangla", "has_text": [False, True, True, True, True, True],
                        "ocr_mean_conf": [None, .8, .8, .8, .8, .8], "text": "x", "width": 100, "height": 100})
    e = build_error_table(pred, pt, pv, dft, {})
    cats = dict(zip(e["image_id"], e["error_category"]))
    assert cats == {0: "ocr_related", 1: "cross_modal", 2: "linguistic", 3: "visual", 4: "contextual_cultural", 5: ""}
    assert category_counts(e)["total_errors"].item() == 5


# ---------- augmentation ----------
def test_augmentation_dev_only(synth):
    df, Xt, Xv, labels, K = synth
    dev = df[df["split"] != "test"]
    aug = romanized_copies(dev)
    assert len(aug) == sum(has_bangla(t) for t in dev["text"]) and not any(has_bangla(t) for t in aug["text_aug"])
    Xa = np.zeros((len(aug), Xt.shape[1]), np.float32)
    a, b, y, n0, na = augmented_training_arrays(Xt, Xv, labels, df, aug, Xa)
    assert len(a) == len(b) == n0 + na and all(len(v) == n0 + na for v in y.values())
    test_ids = df.loc[df["split"] == "test", "image_id"].to_numpy()
    bad = aug.head(len(test_ids)).copy()
    bad["image_id"] = test_ids[:len(bad)]
    with pytest.raises(AssertionError):
        augmented_training_arrays(Xt, Xv, labels, df, bad, Xa[:len(bad)])


# ---------- summary ----------
def test_summary_on_empty_experiments(tmp_path):
    md, s = build_summary(tmp_path / "exp", tmp_path / "processed")
    assert "Limitations" in md and "To be written by the authors" in md and s == {}


def test_excel_export(tmp_path):
    import json

    from openpyxl import load_workbook

    from toonsense.excel_export import export_workbook

    exp, proc = tmp_path / "experiments", tmp_path / "processed"
    (exp / "01_text_encoders").mkdir(parents=True)
    (exp / "06_final_model").mkdir()
    proc.mkdir()
    pd.DataFrame({"encoder": ["a", "b"], "cv_f1_mean": [0.41234, 0.4]}).to_csv(exp / "01_text_encoders/ranking.csv",
                                                                             index=False)
    (exp / "06_final_model/final_model_config.json").write_text(json.dumps({"fusion": "concat_lr", "hp": {"C": 0.01}}))
    pd.DataFrame({"image_id": [1, 2], "text": ["=SUM(A1)", "বাংলা\x07 text"]}).to_csv(proc / "cmban_processed.csv",
                                                                                   index=False)
    pd.DataFrame({"x": [1]}).to_csv(exp / "07_test_evaluation_not_a_dir.csv", index=False)  # ignored: not a stage dir
    out = export_workbook(exp, proc, tmp_path / "r.xlsx")
    wb = load_workbook(out)
    assert wb.sheetnames == ["README", "00 cmban_processed", "01 ranking", "06 final_model_config"]
    ws = wb["00 cmban_processed"]
    assert ws["B2"].value == "=SUM(A1)" and ws["B2"].data_type == "s"   # stays text, never a formula
    assert ws["B3"].value == "বাংলা text"                                # control char stripped, Bangla kept
    assert wb["01 ranking"]["B2"].value == 0.41234                        # full precision kept
    kv = {r[0]: r[1] for r in wb["06 final_model_config"].iter_rows(min_row=2, values_only=True)}
    assert kv == {"fusion": "concat_lr", "hp.C": 0.01}
    assert all(len(s) <= 31 for s in wb.sheetnames)
