"""Stage 5-7 tests (offline, synthetic). Text features carry some tasks, image features others,
so fusion must beat either modality alone. Test rows are NaN: any use of them would crash."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.classifiers import (CLASSIFIERS, LateClassifier, ProbaClassifier, build_representation,  # noqa: E402
                                   cv_splits)
from toonsense.config import load_config  # noqa: E402
from toonsense.fusion import FUSION_KINDS, FusionModel  # noqa: E402
from toonsense.splits import make_splits  # noqa: E402
from toonsense.stages import compare_classifiers, compare_fusions, compare_pairs  # noqa: E402

CFG = load_config()
FAST = {"hidden": 32, "lr": 0.01, "weight_decay": 0.01, "max_epochs": 30, "patience": 5, "batch_size": 32}
TASKS = list(CFG["tasks"])
TEXT_TASKS, IMAGE_TASKS = TASKS[:3], TASKS[3:]


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(1)
    n = 260
    df = pd.DataFrame({"image_id": np.arange(n),
                       "language_group": rng.choice(["Bangla", "English", "Code-mixed (Bangla+English)"], n)})
    for task, spec in CFG["tasks"].items():
        k = len(spec["classes"])
        df[f"y_{task}"] = rng.integers(0, k, n)
        df[spec["column"]] = np.array(spec["classes"])[df[f"y_{task}"]]
    cfg = copy.deepcopy(CFG)
    cfg["splits"]["cv_seeds"] = [42]
    s = make_splits(df, [s["column"] for s in cfg["tasks"].values()], 0.2, 0.1, 5, [42], 42)
    df = df.merge(s, on="image_id")
    test = (df["split"] == "test").to_numpy()

    def onehot(tasks, strength):
        cols = []
        for t in tasks:
            y = df[f"y_{t}"].to_numpy()
            cols.append(np.eye(len(CFG["tasks"][t]["classes"]))[y] * strength)
        X = np.hstack(cols + [rng.normal(size=(n, 6))])
        X = X + rng.normal(scale=1.0, size=X.shape)
        X[test] = np.nan
        return X

    F = {"t_good": onehot(TEXT_TASKS, 2.5), "t_bad": onehot(TEXT_TASKS, 0.0),
         "i_good": onehot(IMAGE_TASKS, 2.5), "i_bad": onehot(IMAGE_TASKS, 0.0)}
    return df, cfg, F


def _xy(F, df, task):
    tr = np.flatnonzero(df["split"] == "train")
    return F["t_good"][tr], F["i_good"][tr], df[f"y_{task}"].to_numpy()[tr]


# ---------- fusion models ----------
@pytest.mark.parametrize("kind", FUSION_KINDS)
def test_fusion_model_interface(synth, kind):
    df, _, F = synth
    Xt, Xv, y = _xy(F, df, "overall")
    m = FusionModel(kind, n_classes=5, seed=0, C=0.1, dropout=0.2, **FAST).fit(Xt, Xv, y)
    p = m.predict_proba(Xt, Xv)
    assert p.shape == (len(y), 5) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert m.predict(Xt, Xv).shape == (len(y),)
    r = m.transform(Xt, Xv)
    assert r.shape[0] == len(y) and np.isfinite(r).all()
    if kind == "gmu":
        z = m.gate_values(Xt, Xv)
        assert ((z >= 0) & (z <= 1)).all()


def test_absent_class_gets_zero_probability(synth):
    df, _, F = synth
    Xt, Xv, y = _xy(F, df, "overall")
    keep = y != 4
    m = FusionModel("concat_lr", n_classes=5, seed=0).fit(Xt[keep], Xv[keep], y[keep])
    assert m.predict_proba(Xt, Xv)[:, 4].max() == 0


# ---------- classifiers ----------
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_classifier_interface(synth, name):
    df, _, F = synth
    Xt, _, y = _xy(F, df, "overall")
    hp = {"n_estimators": 30} if name in ("rf", "xgboost") else {}
    keep = y != 4  # also exercises label remapping for an absent class
    c = ProbaClassifier(name, 5, 0, neural_kw=FAST, **hp).fit(Xt[keep], y[keep])
    p = c.predict_proba(Xt)
    assert p.shape == (len(y), 5) and np.allclose(p.sum(1), 1, atol=1e-5) and p[:, 4].max() == 0


def test_late_classifier(synth):
    df, _, F = synth
    Xt, Xv, y = _xy(F, df, "overall")
    m = LateClassifier(lambda: ProbaClassifier("logreg", 5, 0)).fit(Xt, Xv, y)
    assert m.predict_proba(Xt, Xv).shape == (len(y), 5)


def test_representation_fitted_on_train_rows_only(synth):
    df, _, F = synth
    s, k, tr, ev = cv_splits(df, [42])[0]
    y = df["y_overall"].to_numpy()
    a_tr, a_ev = build_representation("gmu", {"dropout": 0.2}, F["t_good"], F["i_good"], y, tr, ev, 5, 0, FAST)
    assert a_tr[0].shape == (len(tr), FAST["hidden"]) and a_ev[0].shape == (len(ev), FAST["hidden"])
    l_tr, _ = build_representation("late", {}, F["t_good"], F["i_good"], y, tr, ev, 5, 0)
    assert len(l_tr) == 2  # late fusion keeps modalities separate


# ---------- stage runners ----------
def test_stage5_pairs(synth, tmp_path):
    df, cfg, F = synth
    ft = {"t_good": F["t_good"], "t_bad": F["t_bad"]}
    fi = {"i_good": F["i_good"], "i_bad": F["i_bad"]}
    meta = {"n_params_m": 1.0, "timing": {"inference_ms_per_sample": 1.0}}
    mt, mi = {k: meta for k in ft}, {k: meta for k in fi}
    uni_t = pd.DataFrame([{"encoder": e, "task": t, "f1_mean": 0.3} for e in ft for t in TASKS])
    uni_i = pd.DataFrame([{"encoder": e, "task": t, "f1_mean": 0.3} for e in fi for t in TASKS])
    sel = compare_pairs(list(ft), list(fi), ft, fi, mt, mi, df, cfg, tmp_path, C_grid=(0.1,),
                        unimodal_summaries=(uni_t, uni_i))
    assert sel["best_pair"] == "t_good + i_good" and sel["n_pairs"] == 4
    r = pd.read_csv(tmp_path / "ranking.csv")
    assert len(r) == 4 and {"total_inference_ms_per_sample", "feature_dim", "encoder_params_m"} <= set(r.columns)
    for f in ["pair_matrix_cv_f1.csv", "best_pair_vs_unimodal.csv", "figures/pair_matrix.png", "selection.json",
              "table_cv_macro_f1.csv", "figures/ranking.png"]:
        assert (tmp_path / f).exists(), f


def test_stage6_fusions(synth, tmp_path):
    df, cfg, F = synth
    grids = {k: ([{"C": 0.1}] if k in ("concat_lr", "late") else [{"dropout": 0.2}]) for k in FUSION_KINDS}
    sel = compare_fusions("t_good", "i_good", F["t_good"], F["i_good"], df, cfg, tmp_path, grids, FAST)
    assert sel["best_fusion"] in FUSION_KINDS
    r = pd.read_csv(tmp_path / "ranking.csv")
    assert set(r["fusion"]) == set(FUSION_KINDS)
    assert r["cv_f1_mean"].max() > 0.5  # both modalities' signal is used
    assert (tmp_path / "gmu_gate_by_language_group_val.csv").exists()


@pytest.mark.parametrize("fusion_kind", ["gmu", "late"])
def test_stage7_classifiers_and_final_config(synth, tmp_path, fusion_kind):
    df, cfg, F = synth
    grids = {"logreg": [{"C": 0.1}], "svm": [{"C": 1.0}], "rf": [{"n_estimators": 30}],
             "xgboost": [{"n_estimators": 30}], "mlp": [{"dropout": 0.2}]}
    hp = {t: {"dropout": 0.2} for t in TASKS} if fusion_kind == "gmu" else {t: {"C": 0.1} for t in TASKS}
    out = tmp_path / "05_classifiers"
    final = compare_classifiers(fusion_kind, hp, "t_good", "i_good", F["t_good"], F["i_good"], df, cfg, out,
                                grids, FAST)
    assert final["classifier"] in CLASSIFIERS and final["fusion"] == fusion_kind
    assert "NOT yet evaluated" in final["status"]
    saved = json.loads((tmp_path / "06_final_model" / "final_model_config.json").read_text())
    assert saved == final
    r = pd.read_csv(out / "ranking.csv")
    assert set(r["classifier"]) == set(CLASSIFIERS)
