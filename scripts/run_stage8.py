"""Stage 8: final evaluation, robustness, explainability, error analysis, mitigation, summary.

    python scripts/run_stage8.py --part test         # 07_test_evaluation (runs ONCE; --force-retest to redo)
    python scripts/run_stage8.py --part robustness   # 08_robustness
    python scripts/run_stage8.py --part explain      # 09_explainability   (needs --part test first)
    python scripts/run_stage8.py --part errors       # 10_error_analysis   (needs --part test first)
    python scripts/run_stage8.py --part augment      # 11_romanization_augmentation
    python scripts/run_stage8.py --part summary      # experiments/SUMMARY.md + summary.json
    python scripts/run_stage8.py --part all

The final model = Stage 7 configuration refit on ALL dev rows (train + val); saved once to
experiments/06_final_model/final_model.joblib and reused by every part.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toonsense.config import load_config, set_seed, setup_cache_dirs  # noqa: E402

CSV_KW = dict(index=False, encoding="utf-8-sig")


def setup(args) -> SimpleNamespace:
    cfg = load_config()
    dirs = setup_cache_dirs(cfg)
    set_seed(cfg["seed"])
    from toonsense.data import load_processed, n_classes, task_labels
    from toonsense.features import load_modality_features
    from toonsense.final_model import FinalModel, load_final_config

    exp = Path(cfg["paths"]["experiments"])
    df = load_processed(cfg, require_complete_ocr=True)
    final_cfg = load_final_config(exp)
    labels, K = task_labels(df, cfg), n_classes(cfg)
    tn, iname = final_cfg["text_encoder"], final_cfg["image_encoder"]
    ft, mt, miss_t = load_modality_features(cfg, dirs["embeddings"], df, "text", [tn])
    fi, mi, miss_i = load_modality_features(cfg, dirs["embeddings"], df, "image", [iname])
    if miss_t or miss_i:
        sys.exit(f"[stage8] missing feature caches: {miss_t + miss_i}")
    Xt, Xv = ft[tn], fi[iname]
    mpath = exp / "06_final_model" / "final_model.joblib"
    model = None
    if mpath.exists():
        model = FinalModel.load(mpath)
        if model.config != final_cfg:
            model = None
    if model is None:
        print("[stage8] fitting final model on all dev rows (train+val)...", flush=True)
        model = FinalModel(final_cfg, K, cfg["seed"], cfg["fusion"]["neural"]).fit(Xt, Xv, labels, df)
        model.save(mpath)
    test = (df["split"] == "test").to_numpy()
    return SimpleNamespace(cfg=cfg, dirs=dirs, exp=exp, df=df, final_cfg=final_cfg, labels=labels, K=K,
                           class_names={t: s["classes"] for t, s in cfg["tasks"].items()}, Xt=Xt, Xv=Xv,
                           model=model, test=test, df_test=df[test].reset_index(drop=True),
                           labels_test={t: y[test] for t, y in labels.items()}, tn=tn, iname=iname,
                           boxes=json.loads((Path(cfg["paths"]["processed"]) / "text_boxes.json").read_text("utf-8")))


# ---------------------------------------------------------------- 8a test
def part_test(c, force: bool):
    from toonsense.evaluation import class_distribution, evaluate_predictions, unimodal_reference
    from toonsense.features import load_modality_features
    from toonsense.reporting import confusion_grid

    out = c.exp / "07_test_evaluation"
    if (out / "test_metrics_per_task.csv").exists() and not force:
        print(f"[test] results already exist in {out}; the test split is evaluated once. "
              "Use --force-retest only if the final model changed (and report that you did).")
        return
    out.mkdir(parents=True, exist_ok=True)
    Xt, Xv = c.Xt[c.test], c.Xv[c.test]
    probs = {t: c.model.predict_proba(t, Xt, Xv) for t in c.labels}
    preds = {t: p.argmax(1) for t, p in probs.items()}
    res = {"final_model": evaluate_predictions("final_model", preds, probs, c.labels_test, c.K, c.class_names,
                                               c.df_test, seed=c.cfg["seed"])}
    for mod, d in [("text", "01_text_encoders"), ("image", "02_image_encoders")]:
        best = json.loads((c.exp / d / "top3.json").read_text())["selected"][0]
        summ = pd.read_csv(c.exp / d / "cv_summary_per_task.csv")
        C = dict(zip(summ.loc[summ.encoder == best, "task"], summ.loc[summ.encoder == best, "C"]))
        f, _, _ = load_modality_features(c.cfg, c.dirs["embeddings"], c.df, mod, [best])
        p_, pr_ = unimodal_reference(f[best], c.labels, c.K, c.df, C, c.cfg["seed"])
        name = f"{mod}_only_{best}"
        res[name] = evaluate_predictions(name, p_, pr_, c.labels_test, c.K, c.class_names, c.df_test,
                                         seed=c.cfg["seed"])
    for key, fname in [("per_task", "test_metrics_per_task.csv"), ("per_class", "test_metrics_per_class.csv"),
                       ("by_language_group", "test_metrics_by_language_group.csv"),
                       ("predictions", "test_predictions.csv")]:
        pd.concat([r[key] for r in res.values()]).to_csv(out / fname, **CSV_KW)
    cms = res["final_model"]["confusion"]
    (out / "confusion_matrices_final_model.json").write_text(
        json.dumps({t: {"classes": c.class_names[t], "matrix": m.tolist()} for t, m in cms.items()}, indent=2,
                   ensure_ascii=False), encoding="utf-8")
    confusion_grid(cms, c.class_names, out / "figures" / "confusion_final_model", "Final model: test confusion matrices")
    class_distribution(c.df, c.cfg).to_csv(out / "class_distribution_by_split.csv", **CSV_KW)
    pt = res["final_model"]["per_task"]
    (out / "test_summary.json").write_text(json.dumps({
        "final_model": c.final_cfg, "n_test": int(c.test.sum()), "n_train_final_model": c.model.n_train,
        "mean_macro_f1": float(pt["f1"].mean()), "mean_accuracy": float(pt["accuracy"].mean()),
        "per_task": pt.to_dict("records"),
        "note": "Single evaluation on the untouched test split. CV results (Stages 3-7) are reported separately."},
        indent=2, default=str), encoding="utf-8")
    print(pd.concat([r["per_task"] for r in res.values()])[["model", "task", "accuracy", "f1", "f1_ci_low",
                                                             "f1_ci_high"]].to_string(index=False))


# ---------------------------------------------------------------- 8b robustness
def perturbed_features(c, out: Path | None):
    from toonsense.encoders import build_image_encoder, build_text_encoder
    from toonsense.robustness import (changed_masks, extract_perturbed_images, extract_perturbed_text,
                                      perturbed_texts)

    root = c.dirs["embeddings"] / "perturbed"
    pt = perturbed_texts(c.df_test)
    tfeats = extract_perturbed_text(build_text_encoder(c.tn), pt, root)
    ex_id = next((int(i) for i in c.df_test["image_id"] if c.boxes.get(str(i))), None)
    ifeats, ichg = extract_perturbed_images(build_image_encoder(c.iname), c.df_test, c.cfg["paths"]["images"],
                                            c.boxes, root, example_dir=(out / "examples") if out else None,
                                            example_id=ex_id)
    ids = c.df_test["image_id"].tolist()
    tchg = changed_masks(pt.rename(columns={"changed": "changed"}), ids)
    return pt, tfeats, ifeats, tchg, changed_masks(ichg, ids), ichg


def part_robustness(c):
    from toonsense.reporting import severity_lines, task_heatmap
    from toonsense.robustness import evaluate_conditions, summarize_robustness

    out = c.exp / "08_robustness"
    out.mkdir(parents=True, exist_ok=True)
    pt, tf, vf, tchg, vchg, ichg = perturbed_features(c, out)
    pt.to_csv(out / "perturbed_test_texts.csv", **CSV_KW)
    pd.concat([pt.groupby(["ptype", "severity"])["changed"].mean().rename("changed_share").reset_index()
                 .assign(modality="text"),
               ichg.groupby(["ptype", "severity"])["changed"].mean().rename("changed_share").reset_index()
                 .assign(modality="image")]).to_csv(out / "perturbation_change_rates.csv", **CSV_KW)
    long, by_group = evaluate_conditions(c.model, c.labels_test, c.K, c.Xt[c.test], c.Xv[c.test], tf, vf, tchg, vchg,
                                         c.df_test["language_group"].to_numpy())
    long.to_csv(out / "robustness_long.csv", **CSV_KW)
    by_group.to_csv(out / "robustness_by_language_group.csv", **CSV_KW)
    summ = summarize_robustness(long)
    summ.to_csv(out / "robustness_summary.csv", **CSV_KW)
    base = float(summ.loc[summ["condition"] == "1_orig_text+orig_image", "f1"].iloc[0])
    t2 = summ[summ["condition"] == "2_pert_text+orig_image"].assign(panel="text perturbed, image original",
                                                                    series=lambda d: d["text_perturbation"])
    t3 = summ[summ["condition"] == "3_orig_text+pert_image"].assign(panel="image perturbed, text original",
                                                                    series=lambda d: d["image_perturbation"])
    severity_lines(pd.concat([t2, t3]), out / "figures" / "robustness_severity", "Final model under perturbation",
                   "panel", "series", value="f1", baseline=base)
    c4 = summ[(summ["condition"] == "4_pert_text+pert_image") & (summ["severity"] == 3)]
    task_heatmap(c4.rename(columns={"image_perturbation": "task"}), out / "figures" / "both_perturbed_s3",
                 "Text x image perturbed (severity 3): mean macro-F1 drop", value="abs_drop_f1",
                 label_col="text_perturbation", cbar_label="absolute macro-F1 drop")
    print(summ[summ["severity"].isin([0, 3])].groupby("condition")[["f1", "abs_drop_f1", "flip_rate"]].mean())


# ---------------------------------------------------------------- 8c explainability
def part_explain(c, n_correct: int, n_incorrect: int, steps: int):
    from toonsense.encoders import build_image_encoder, build_text_encoder
    from toonsense.explain import (cam_to_original, grad_cam, integrated_gradients_text, occlusion_image,
                                   occlusion_text, render_explanation, select_examples, text_region_mass)
    from toonsense.image_prep import image_path, load_rgb

    pp = c.exp / "07_test_evaluation" / "test_predictions.csv"
    if not pp.exists():
        sys.exit("[explain] run --part test first")
    out = c.exp / "09_explainability"
    preds = pd.read_csv(pp)
    ex = select_examples(preds[preds["model"] == "final_model"], n_correct, n_incorrect)
    pos = {int(i): k for k, i in enumerate(c.df["image_id"])}
    text_res, img_res = {}, {}
    te = build_text_encoder(c.tn).load()
    for r in ex.itertuples():
        k, tm = pos[r.image_id], c.model.tasks[r.task]
        text = c.df.at[k, "text"]
        if not text:
            text_res[(r.image_id, r.task)] = {"method": "none (no OCR text)", "words": [], "ig_delta": None}
        elif tm.differentiable:
            text_res[(r.image_id, r.task)] = integrated_gradients_text(te, tm, text, c.Xv[k], int(r.pred), steps)
        else:
            text_res[(r.image_id, r.task)] = occlusion_text(te, tm, text, c.Xv[k], int(r.pred))
    te.unload()
    ie = build_image_encoder(c.iname).load()
    for r in ex.itertuples():
        k, tm = pos[r.image_id], c.model.tasks[r.task]
        img = load_rgb(image_path(c.cfg["paths"]["images"], r.image_id))
        if tm.differentiable:
            cams = [("grad_cam", grad_cam(ie, tm, img, c.Xt[k], int(r.pred))),
                    ("grad_cam_pp", grad_cam(ie, tm, img, c.Xt[k], int(r.pred), plus=True))]
        else:
            cams = [("occlusion_7x7", occlusion_image(ie, tm, img, c.Xt[k], int(r.pred)))]
        img_res[(r.image_id, r.task)] = (img, [(m, cam_to_original(cm, img.size)) for m, cm in cams])
    ie.unload()
    rows = []
    for r in ex.itertuples():
        tr, (img, cams) = text_res[(r.image_id, r.task)], img_res[(r.image_id, r.task)]
        imethod = " + ".join(m for m, _ in cams)
        masses = {m: text_region_mass(cm, c.boxes.get(str(r.image_id))) for m, cm in cams}
        area = next(iter(masses.values()))[1]
        ok = "correct" if r.correct else "incorrect"
        names = c.class_names[r.task]
        title = f"{r.task} | meme {r.image_id} | true: {names[r.true]} | pred: {names[r.pred]} ({r.confidence:.2f}) - {ok}"
        note = f"text: {tr['method']}; image: {imethod}; final model = {c.final_cfg['text_encoder']} + " \
               f"{c.final_cfg['image_encoder']}, {c.final_cfg['fusion']}, {c.final_cfg['classifier']}"
        labels_ = {"grad_cam": "Grad-CAM", "grad_cam_pp": "Grad-CAM++", "occlusion_7x7": "occlusion 7x7"}
        render_explanation(img, [(labels_[m], cm) for m, cm in cams], tr["words"], title,
                           out / "figures" / f"{r.task}_{r.image_id}_{ok}", note)
        top = sorted(tr["words"], key=lambda w: abs(w[1]), reverse=True)[:5]
        rows.append({"image_id": r.image_id, "task": r.task, "true": names[r.true], "pred": names[r.pred],
                     "confidence": r.confidence, "correct": r.correct, "text_method": tr["method"],
                     "image_method": imethod, "ig_delta": tr.get("ig_delta"),
                     "top_words": json.dumps(top, ensure_ascii=False),
                     **{f"image_attr_mass_in_text_boxes_{m}": ms for m, (ms, _) in masses.items()},
                     "text_box_area_share": area})
        (out / "attributions").mkdir(parents=True, exist_ok=True)
        (out / "attributions" / f"{r.task}_{r.image_id}.json").write_text(
            json.dumps({"words": tr["words"], **{k2: v for k2, v in tr.items() if k2 != "words"}},
                       ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "explanations_summary.csv", **CSV_KW)
    print(f"[explain] {len(rows)} explanations -> {out}")


# ---------------------------------------------------------------- 8d errors
def part_errors(c):
    from toonsense.error_analysis import (CATEGORIES, association_tests, build_error_table, category_counts,
                                          manual_review_sample)
    from toonsense.reporting import stacked_share_bars

    pp = c.exp / "07_test_evaluation" / "test_predictions.csv"
    if not pp.exists():
        sys.exit("[errors] run --part test first")
    preds = pd.read_csv(pp)
    out = c.exp / "10_error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    pt = preds[preds["model"].str.startswith("text_only")]
    pv = preds[preds["model"].str.startswith("image_only")]
    err = build_error_table(preds[preds["model"] == "final_model"], pt, pv, c.df_test, c.boxes)
    err.to_csv(out / "test_predictions_with_error_categories.csv", **CSV_KW)
    cc = category_counts(err)
    cc.to_csv(out / "error_category_counts.csv", **CSV_KW)
    e = err[~err["correct"]]
    pd.crosstab([e["task"], e["language_group"]], e["error_category"]).reset_index().to_csv(
        out / "error_category_by_language_group.csv", **CSV_KW)
    association_tests(err).to_csv(out / "association_tests.csv", **CSV_KW)
    manual_review_sample(err).to_csv(out / "manual_review_sample.csv", **CSV_KW)
    stacked_share_bars(cc, "task", CATEGORIES, out / "figures" / "error_categories", "Error categories per task (heuristic)")
    print(cc.to_string(index=False))


# ---------------------------------------------------------------- 8e augmentation
def part_augment(c):
    from toonsense.augment import augmented_training_arrays, compare_models, romanized_copies
    from toonsense.data import text_hash
    from toonsense.encoders import build_text_encoder
    from toonsense.features import load_cached, save_cached
    from toonsense.final_model import FinalModel
    from toonsense.robustness import evaluate_conditions

    out = c.exp / "11_romanization_augmentation"
    out.mkdir(parents=True, exist_ok=True)
    aug = romanized_copies(c.df[c.df["split"] != "test"], c.cfg["seed"])
    aug.to_csv(out / "romanized_training_copies.csv", **CSV_KW)
    ids, texts = aug["image_id"].tolist(), aug["text_aug"].tolist()
    fp = f"{c.tn}|aug|" + text_hash(ids, texts)
    root = c.dirs["embeddings"] / "augment" / c.tn
    hit = load_cached(root, "text", "romanized", ids, fp)
    if hit is None:
        te = build_text_encoder(c.tn).load()
        X_aug = np.concatenate([te.encode(texts[b:b + 16]) for b in range(0, len(texts), 16)]).astype(np.float32)
        te.unload()
        save_cached(root, "text", "romanized", ids, X_aug, {"input_fingerprint": fp})
    else:
        X_aug = hit[0]
    Xt_tr, Xv_tr, y_tr, n0, na = augmented_training_arrays(c.Xt, c.Xv, c.labels, c.df, aug, X_aug)
    aug_model = FinalModel(c.final_cfg, c.K, c.cfg["seed"], c.cfg["fusion"]["neural"]).fit_arrays(Xt_tr, Xv_tr, y_tr)
    _, tf, vf, tchg, vchg, _ = perturbed_features(c, None)
    args = (c.labels_test, c.K, c.Xt[c.test], c.Xv[c.test], tf, vf, tchg, vchg)
    lo, _ = evaluate_conditions(c.model, *args)
    la, _ = evaluate_conditions(aug_model, *args)
    comp = compare_models(lo, la)
    comp.to_csv(out / "augmentation_comparison_long.csv", **CSV_KW)
    summ = (comp.groupby(["condition", "text_perturbation", "severity"])[["f1_original_model", "f1_augmented_model",
                                                                          "delta_f1"]].mean().reset_index())
    summ = summ[(summ["condition"].str.startswith(("1_", "2_")))]
    summ.to_csv(out / "augmentation_comparison_summary.csv", **CSV_KW)
    (out / "augmentation_config.json").write_text(json.dumps({
        "n_dev_rows": n0, "n_augmented_copies": na, "augmentation": "full Romanization of Bangla-script OCR text",
        "hyperparameters": "unchanged from the final configuration (no re-tuning)",
        "caveat": "augmentation and the 'transliteration' test perturbation share one scheme -> optimistic there"},
        indent=2), encoding="utf-8")
    print(summ.to_string(index=False))


def part_summary(c):
    from toonsense.summary import build_summary

    md, s = build_summary(c.exp, Path(c.cfg["paths"]["processed"]))
    (c.exp / "SUMMARY.md").write_text(md, encoding="utf-8")
    (c.exp / "summary.json").write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    print(f"[summary] -> {c.exp / 'SUMMARY.md'}")
    from toonsense.excel_export import export_workbook

    xl = export_workbook(c.exp, Path(c.cfg["paths"]["processed"]), c.exp / "ToonSense_results.xlsx")
    print(f"[summary] -> {xl}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["test", "robustness", "explain", "errors", "augment", "summary", "all"],
                    required=True)
    ap.add_argument("--force-retest", action="store_true")
    ap.add_argument("--explain-correct", type=int, default=2)
    ap.add_argument("--explain-incorrect", type=int, default=2)
    ap.add_argument("--ig-steps", type=int, default=128)  # 32 steps left completeness gaps up to 0.25
    args = ap.parse_args()
    c = setup(args)
    parts = ["test", "robustness", "explain", "errors", "augment", "summary"] if args.part == "all" else [args.part]
    for p in parts:
        print(f"\n===== Stage 8: {p} =====", flush=True)
        if p == "test":
            part_test(c, args.force_retest)
        elif p == "robustness":
            part_robustness(c)
        elif p == "explain":
            part_explain(c, args.explain_correct, args.explain_incorrect, args.ig_steps)
        elif p == "errors":
            part_errors(c)
        elif p == "augment":
            part_augment(c)
        else:
            part_summary(c)


if __name__ == "__main__":
    main()
