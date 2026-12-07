"""Stage 3/4: compare frozen encoders of one modality and select the top-k.

Ranking criterion: macro-F1 averaged over the five tasks, from 5-fold x 3-seed CV on the dev
set (train + val), with the probe's C chosen per task inside the same CV (identical procedure for
every encoder, so any optimism is shared). The train->val hold-out score is reported alongside.
The test split is never loaded into any fit or evaluation here (guarded in probe.py).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import n_classes, task_labels
from .probe import run_baselines_cv, run_cv, run_holdout, run_mean_f1, select_C, summarize_cv
from .reporting import ranking_bar, task_heatmap


def compare_encoders(modality: str, feats: dict[str, np.ndarray], metas: dict[str, dict], df: pd.DataFrame,
                     cfg: dict, out_dir: Path, protocol: str = "cv", top_k: int = 3,
                     C_grid=(0.01, 0.1, 1.0), save_heads: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels, K = task_labels(df, cfg), n_classes(cfg)
    seeds = cfg["splits"]["cv_seeds"]

    all_cv, summaries, holdouts, rank_rows = [], [], [], []
    for name, X in feats.items():
        t0 = time.perf_counter()
        print(f"[compare] {name}: X={X.shape}", flush=True)
        cv = run_cv(X, labels, K, df, seeds, C_grid, tag=name)
        C = select_C(cv)
        summ = summarize_cv(cv, C)
        per_run = run_mean_f1(cv, C)
        ho, models = run_holdout(X, labels, K, df, C, cfg["seed"], tag=name)
        if save_heads:
            hd = out_dir / "heads"
            hd.mkdir(exist_ok=True)
            for task, m in models.items():
                joblib.dump(m, hd / f"{name}__{task}.joblib")
        m = metas.get(name, {})
        tm = m.get("timing", {})
        rank_rows.append({
            "encoder": name, "model_id": m.get("model_id"), "dim": int(X.shape[1]), "n_params_m": m.get("n_params_m"),
            "cv_f1_mean": per_run.mean(), "cv_f1_std": per_run.std(ddof=1),
            "cv_accuracy_mean": summ["accuracy_mean"].mean(), "cv_precision_mean": summ["precision_mean"].mean(),
            "cv_recall_mean": summ["recall_mean"].mean(),
            "holdout_val_f1_mean": ho["f1"].mean(), "holdout_val_accuracy_mean": ho["accuracy"].mean(),
            "holdout_val_precision_mean": ho["precision"].mean(), "holdout_val_recall_mean": ho["recall"].mean(),
            "feature_extraction_seconds": tm.get("encode_seconds"), "model_load_seconds": tm.get("load_seconds"),
            "inference_ms_per_sample": tm.get("inference_ms_per_sample"),
            "probe_train_seconds_holdout": ho["fit_seconds"].sum(),
            "probe_predict_ms_per_sample": ho["predict_ms_per_sample"].mean(),
            "comparison_seconds": time.perf_counter() - t0,
            **({k: m[k] for k in ("truncated_pct", "unk_token_pct", "normalizer") if k in m}),
        })
        all_cv.append(cv)
        summaries.append(summ)
        holdouts.append(ho)

    cv_all = pd.concat(all_cv, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    holdout = pd.concat(holdouts, ignore_index=True)
    base = run_baselines_cv(labels, K, df, seeds)
    base_summ = summarize_cv(base, None)

    crit = "cv_f1_mean" if protocol == "cv" else "holdout_val_f1_mean"
    ranking = pd.DataFrame(rank_rows).sort_values(crit, ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    top = ranking["encoder"].head(top_k).tolist()
    maj = base[base["encoder"] == "baseline_majority"].groupby(["seed", "fold"])["f1"].mean().mean()

    # wide publication table: encoder x task, "mean ± std" CV macro-F1, plus overall
    wide = summary.assign(cell=lambda d: d["f1_mean"].map("{:.3f}".format) + " ± " + d["f1_std"].map("{:.3f}".format))
    wide = wide.pivot(index="encoder", columns="task", values="cell").reindex(ranking["encoder"])
    wide["overall (mean of tasks)"] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(ranking["cv_f1_mean"], ranking["cv_f1_std"])]

    cv_all.to_csv(out_dir / "cv_runs.csv", index=False)
    summary.to_csv(out_dir / "cv_summary_per_task.csv", index=False)
    holdout.to_csv(out_dir / "holdout_val_per_task.csv", index=False)
    base_summ.to_csv(out_dir / "baselines_cv_per_task.csv", index=False)
    ranking.to_csv(out_dir / "ranking.csv", index=False)
    wide.to_csv(out_dir / "table_cv_macro_f1.csv", encoding="utf-8-sig")

    sel = {"modality": modality, "top_k": top_k, "selected": top, "criterion": crit, "protocol": protocol,
           "scores": {r.encoder: round(float(getattr(r, crit)), 4) for r in ranking.itertuples()},
           "majority_baseline_cv_f1": round(float(maj), 4),
           "note": "Selection uses dev data only (train+val CV / train->val). Test split untouched."}
    (out_dir / f"top{top_k}.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(
        {"modality": modality, "protocol": protocol, "C_grid": list(C_grid), "cv_seeds": seeds,
         "cv_folds": cfg["splits"]["cv_folds"], "seed": cfg["seed"], "encoders": metas,
         "probe": "StandardScaler -> LogisticRegression(multinomial, class_weight=balanced, max_iter=3000)",
         "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    figs = out_dir / "figures"
    label = "Text" if modality == "text" else "Image"
    ranking_bar(ranking, top_k, figs / "ranking", f"{label} encoders: frozen-feature linear probe", baseline=maj)
    task_heatmap(summary, figs / "task_heatmap", f"{label} encoders: CV macro-F1 per task",
                 order=ranking["encoder"].tolist())
    print(f"[compare] top-{top_k} {modality} encoders by {crit}: {top}")
    return sel
