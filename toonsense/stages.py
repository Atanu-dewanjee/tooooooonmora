"""Stage runners for the multimodal part of the pipeline.

  Stage 5  compare_pairs        all top-3 text x top-3 image pairs, identical Concat-LR baseline fusion
  Stage 6  compare_fusions      5 fusion strategies on the selected pair
  Stage 7  compare_classifiers  5 classifiers on the selected fused representation -> final config

Each stage is selected on dev-only CV macro-F1 (mean of the five tasks), reports the train->val
hold-out alongside, and writes the same set of artefacts via write_stage().
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .classifiers import cv_splits, holdout_split, run_classifier_eval
from .cvrun import (Candidate, at_selected, rank, run_candidates_cv, run_holdout_candidates, select_hp, summarize,
                    wide_table)
from .data import n_classes, task_labels
from .fusion import FUSION_KINDS, fusion_factory
from .reporting import ranking_bar, task_heatmap

NEURAL_FUSIONS = ("concat_mlp", "gmu", "bilinear")


def _jsonable_sel(sel: dict) -> dict:
    out: dict = {}
    for (c, t), h in sel.items():
        out.setdefault(c, {})[t] = json.loads(h)
    return out


def write_stage(out_dir: Path, tag_col: str, cv: pd.DataFrame, sel: dict, holdout_sel: pd.DataFrame, title: str,
                selection: dict, config: dict, extra_rank_cols: pd.DataFrame | None = None) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_sel = at_selected(cv, sel, tag_col)
    summary = summarize(cv_sel, tag_col)
    ranking = rank(cv_sel, tag_col)
    ho = holdout_sel.groupby(tag_col)[["accuracy", "precision", "recall", "f1"]].mean().add_prefix("holdout_val_")
    ho.columns = [c if c != "holdout_val_f1" else "holdout_val_f1_mean" for c in ho.columns]
    ranking = ranking.merge(ho.reset_index(), on=tag_col, how="left")
    if extra_rank_cols is not None:
        ranking = ranking.merge(extra_rank_cols, on=tag_col, how="left")

    cv.to_csv(out_dir / "cv_runs.csv", index=False)
    summary.to_csv(out_dir / "cv_summary_per_task.csv", index=False)
    holdout_sel.to_csv(out_dir / "holdout_val_per_task.csv", index=False)
    ranking.to_csv(out_dir / "ranking.csv", index=False)
    wide_table(summary, ranking, tag_col).to_csv(out_dir / "table_cv_macro_f1.csv", encoding="utf-8-sig")
    selection = {**selection, "selected_hyperparameters": _jsonable_sel(sel),
                 "scores_cv_f1": {r[tag_col]: round(float(r["cv_f1_mean"]), 4) for _, r in ranking.iterrows()},
                 "note": "Selected on dev-only CV macro-F1 (mean of 5 tasks). Test split untouched."}
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({**config, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                                    indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    figs = out_dir / "figures"
    ranking_bar(ranking, 1, figs / "ranking", title, label_col=tag_col)
    task_heatmap(summary, figs / "task_heatmap", f"{title}: CV macro-F1 per task", order=ranking[tag_col].tolist(),
                 label_col=tag_col)
    return ranking


def _holdout_at_cv_selection(cands, sel, inputs, labels, K, df, seed, tag_col):
    rows, models = run_holdout_candidates(cands, sel, inputs, labels, K, df, seed, tag_col)
    return rows, models


# ------------------------------------------------------------------ Stage 5
def compare_pairs(top_text: list[str], top_image: list[str], ft: dict, fi: dict, mt: dict, mi: dict,
                  df: pd.DataFrame, cfg: dict, out_dir: Path, C_grid=(0.01, 0.1, 1.0),
                  unimodal_summaries: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> dict:
    labels, K, seeds = task_labels(df, cfg), n_classes(cfg), cfg["splits"]["cv_seeds"]
    pairs = [(t, i) for t in top_text for i in top_image]
    names = {f"{t} + {i}": (t, i) for t, i in pairs}
    grid = [{"C": c} for c in C_grid]
    cands = {n: Candidate(fusion_factory("concat_lr"), grid) for n in names}
    inputs = {n: [ft[t], fi[i]] for n, (t, i) in names.items()}
    print(f"[stage5] {len(cands)} pairs x {len(labels)} tasks x {len(grid)} C x {5 * len(seeds)} folds", flush=True)
    cv = run_candidates_cv(cands, inputs, labels, K, df, seeds, tag_col="pair")
    sel = select_hp(cv, "pair")
    ho, _ = _holdout_at_cv_selection(cands, sel, inputs, labels, K, df, cfg["seed"], "pair")

    extra = pd.DataFrame([{
        "pair": n, "text_encoder": t, "image_encoder": i,
        "feature_dim": int(ft[t].shape[1] + fi[i].shape[1]),
        "encoder_params_m": (mt[t].get("n_params_m") or 0) + (mi[i].get("n_params_m") or 0),
        "encoder_inference_ms_per_sample": (mt[t].get("timing", {}).get("inference_ms_per_sample") or 0)
        + (mi[i].get("timing", {}).get("inference_ms_per_sample") or 0),
    } for n, (t, i) in names.items()])
    out_dir = Path(out_dir)
    ranking_tmp = rank(at_selected(cv, sel, "pair"), "pair")
    best = ranking_tmp.iloc[0]["pair"]
    bt, bi = names[best]
    ranking = write_stage(
        out_dir, "pair", cv, sel, ho, "Text + image encoder pairs (Concat-LR)",
        {"stage": 5, "best_pair": best, "text_encoder": bt, "image_encoder": bi, "n_pairs": len(cands),
         "fusion_used_for_all_pairs": "concat_lr"},
        {"stage": 5, "top_text": top_text, "top_image": top_image, "C_grid": list(C_grid), "cv_seeds": seeds},
        extra_rank_cols=extra)
    ranking["total_inference_ms_per_sample"] = ranking["encoder_inference_ms_per_sample"] + ranking["predict_ms_per_sample"]
    ranking.to_csv(out_dir / "ranking.csv", index=False)

    # 3x3 matrix of overall CV macro-F1 (text rows x image columns) + heatmap
    mat = ranking.pivot(index="text_encoder", columns="image_encoder", values="cv_f1_mean").reindex(
        index=top_text, columns=top_image)
    mat.to_csv(out_dir / "pair_matrix_cv_f1.csv")
    long = mat.reset_index().melt(id_vars="text_encoder", var_name="task", value_name="f1_mean")
    task_heatmap(long, out_dir / "figures" / "pair_matrix", "Overall CV macro-F1: text (rows) x image (columns)",
                 order=top_text, label_col="text_encoder")

    # evidence for "why this pair": per task, pair vs its own unimodal components
    if unimodal_summaries is not None:
        st, si = unimodal_summaries
        ps = summarize(at_selected(cv, sel, "pair"), "pair")
        rows = []
        for task in labels:
            rows.append({
                "task": task,
                "best_pair_f1": float(ps.loc[(ps.pair == best) & (ps.task == task), "f1_mean"].iloc[0]),
                "text_only_f1": float(st.loc[(st.encoder == bt) & (st.task == task), "f1_mean"].iloc[0]),
                "image_only_f1": float(si.loc[(si.encoder == bi) & (si.task == task), "f1_mean"].iloc[0]),
                "mean_other_pairs_f1": float(ps.loc[(ps.pair != best) & (ps.task == task), "f1_mean"].mean()),
            })
        pd.DataFrame(rows).to_csv(out_dir / "best_pair_vs_unimodal.csv", index=False)
    print(f"[stage5] best pair: {best}")
    return json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Stage 6
def compare_fusions(text_name: str, image_name: str, Xt, Xv, df: pd.DataFrame, cfg: dict, out_dir: Path,
                    grids: dict, neural_kw: dict, kinds=FUSION_KINDS) -> dict:
    labels, K, seeds = task_labels(df, cfg), n_classes(cfg), cfg["splits"]["cv_seeds"]
    cands = {k: Candidate(fusion_factory(k, **(neural_kw if k in NEURAL_FUSIONS else {})), grids[k]) for k in kinds}
    print(f"[stage6] pair = {text_name} + {image_name}; fusions = {list(cands)}", flush=True)
    cv = run_candidates_cv(cands, [Xt, Xv], labels, K, df, seeds, tag_col="fusion")
    sel = select_hp(cv, "fusion")
    ho, models = _holdout_at_cv_selection(cands, sel, [Xt, Xv], labels, K, df, cfg["seed"], "fusion")
    out_dir = Path(out_dir)
    best = rank(at_selected(cv, sel, "fusion"), "fusion").iloc[0]["fusion"]
    write_stage(out_dir, "fusion", cv, sel, ho, f"Fusion strategies ({text_name} + {image_name})",
                {"stage": 6, "best_fusion": best, "text_encoder": text_name, "image_encoder": image_name},
                {"stage": 6, "grids": grids, "neural": neural_kw, "cv_seeds": seeds})

    # GMU gate analysis on val (z > 0.5 -> leaning on text), by language group
    if "gmu" in cands:
        val = (df["split"] == "val").to_numpy()
        rows = []
        for task in labels:
            z = models[("gmu", task)].gate_values(Xt[val], Xv[val])
            g = pd.DataFrame({"language_group": df.loc[val, "language_group"].to_numpy(), "gate_text_weight": z})
            agg = g.groupby("language_group")["gate_text_weight"].agg(["mean", "count"]).reset_index()
            agg.insert(0, "task", task)
            rows.append(agg)
        pd.concat(rows).to_csv(out_dir / "gmu_gate_by_language_group_val.csv", index=False)
    print(f"[stage6] best fusion: {best}")
    return json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Stage 7
def compare_classifiers(fusion_kind: str, fusion_hp_by_task: dict, text_name: str, image_name: str, Xt, Xv,
                        df: pd.DataFrame, cfg: dict, out_dir: Path, clf_grids: dict, neural_kw: dict) -> dict:
    labels, K, seeds = task_labels(df, cfg), n_classes(cfg), cfg["splits"]["cv_seeds"]
    print(f"[stage7] representation = {fusion_kind} on {text_name} + {image_name}; classifiers = {list(clf_grids)}",
          flush=True)
    cv = run_classifier_eval(fusion_kind, fusion_hp_by_task, Xt, Xv, labels, K, df, cv_splits(df, seeds),
                             clf_grids, neural_kw)
    sel = select_hp(cv, "classifier")
    ho_all = run_classifier_eval(fusion_kind, fusion_hp_by_task, Xt, Xv, labels, K, df,
                                 holdout_split(df, cfg["seed"]), clf_grids, neural_kw, log=False)
    ho = at_selected(ho_all, sel, "classifier")
    out_dir = Path(out_dir)
    ranking = rank(at_selected(cv, sel, "classifier"), "classifier")
    best = ranking.iloc[0]["classifier"]
    final = {
        "text_encoder": text_name, "image_encoder": image_name,
        "fusion": fusion_kind, "fusion_hyperparameters_per_task": fusion_hp_by_task,
        "classifier": best,
        "classifier_hyperparameters_per_task": {t: json.loads(sel[(best, t)]) for t in labels},
        "selection_cv_f1": round(float(ranking.iloc[0]["cv_f1_mean"]), 4),
        "selection_cv_f1_std": round(float(ranking.iloc[0]["cv_f1_std"]), 4),
        "status": "selected on dev only - NOT yet evaluated on the test split (Stage 8)",
    }
    write_stage(out_dir, "classifier", cv, sel, ho, f"Classifiers on {fusion_kind} representation",
                {"stage": 7, "best_classifier": best, "final_model": final},
                {"stage": 7, "grids": clf_grids, "neural": neural_kw, "cv_seeds": seeds,
                 "fusion_kind": fusion_kind, "fusion_hp_by_task": fusion_hp_by_task})
    final_dir = out_dir.parent / "06_final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "final_model_config.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[stage7] best classifier: {best}; final config -> {final_dir}")
    return final
