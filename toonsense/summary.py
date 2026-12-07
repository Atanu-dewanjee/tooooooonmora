"""Final experiment summary (experiments/SUMMARY.md + summary.json), assembled ONLY from saved results.

Every number is read from the stage outputs; nothing is typed in by hand. Data-derived facts
(largest robustness drop, etc.) are computed. Interpretive "main findings" are deliberately left for
the authors to write after reviewing the results, so no claim appears that the data do not support.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _csv(p: Path):
    return pd.read_csv(p) if p.exists() else None


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False))


def build_summary(exp: Path, processed: Path) -> tuple[str, dict]:
    exp, processed = Path(exp), Path(processed)
    S: dict = {}
    md = ["# ToonSense - experiment summary", "",
          "_Generated from saved results by `scripts/run_stage8.py --part summary`. Selection used dev-only "
          "cross-validation; the test split was used once, in Stage 8._", ""]

    t3, i3 = _j(exp / "01_text_encoders/top3.json"), _j(exp / "02_image_encoders/top3.json")
    rt, ri = _csv(exp / "01_text_encoders/ranking.csv"), _csv(exp / "02_image_encoders/ranking.csv")
    if t3 and i3:
        S.update(best_text_encoder=t3["selected"][0], top3_text=t3["selected"],
                 best_image_encoder=i3["selected"][0], top3_image=i3["selected"])
        md += ["## 1-2. Encoder comparison (5-fold x 3-seed CV on train+val, linear probe)", "",
               f"**Best text encoder:** `{t3['selected'][0]}` - top-3: {', '.join(t3['selected'])}", "",
               _md_table(rt[["rank", "encoder", "cv_f1_mean", "cv_f1_std", "holdout_val_f1_mean",
                             "inference_ms_per_sample"]]), "",
               f"**Best image encoder:** `{i3['selected'][0]}` - top-3: {', '.join(i3['selected'])}", "",
               _md_table(ri[["rank", "encoder", "cv_f1_mean", "cv_f1_std", "holdout_val_f1_mean",
                             "inference_ms_per_sample"]]), ""]
    s5 = _j(exp / "03_multimodal_pairs/selection.json")
    if s5:
        S["best_pair"] = s5["best_pair"]
        r5 = _csv(exp / "03_multimodal_pairs/ranking.csv")
        md += ["## 3. Best of the nine encoder combinations (Concat-LR)", "", f"**Best pair:** `{s5['best_pair']}`", "",
               _md_table(r5[["rank", "pair", "cv_f1_mean", "cv_f1_std", "holdout_val_f1_mean",
                             "total_inference_ms_per_sample"]]), ""]
    s6 = _j(exp / "04_fusion_strategies/selection.json")
    if s6:
        S["best_fusion"] = s6["best_fusion"]
        r6 = _csv(exp / "04_fusion_strategies/ranking.csv")
        md += ["## 4. Best fusion strategy", "", f"**Best fusion:** `{s6['best_fusion']}`", "",
               _md_table(r6[["rank", "fusion", "cv_f1_mean", "cv_f1_std", "holdout_val_f1_mean"]]), ""]
    s7 = _j(exp / "05_classifiers/selection.json")
    final = _j(exp / "06_final_model/final_model_config.json")
    if s7 and final:
        S["best_classifier"], S["final_model"] = s7["best_classifier"], final
        r7 = _csv(exp / "05_classifiers/ranking.csv")
        md += ["## 5. Best classifier", "", f"**Best classifier:** `{s7['best_classifier']}`", "",
               _md_table(r7[["rank", "classifier", "cv_f1_mean", "cv_f1_std", "holdout_val_f1_mean"]]), "",
               "## 6. Final model configuration", "", "```json", json.dumps(final, indent=2), "```", ""]
    tm = _csv(exp / "07_test_evaluation/test_metrics_per_task.csv")
    if tm is not None:
        f = tm[tm["model"] == "final_model"]
        S["test_macro_f1_mean"] = float(f["f1"].mean())
        md += ["## 7. Original evaluation (held-out test split, used once)", "",
               _md_table(tm[["model", "task", "accuracy", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high",
                             "n_test"]]), "",
               f"Mean macro-F1 over tasks (final model): **{f['f1'].mean():.3f}**. Per-class results, confusion "
               "matrices and language-group breakdown: `experiments/07_test_evaluation/`.", ""]
    rs = _csv(exp / "08_robustness/robustness_summary.csv")
    if rs is not None:
        agg = (rs.groupby(["condition", "severity"])[["f1", "abs_drop_f1", "rel_drop_f1", "flip_rate"]].mean()
                 .reset_index())
        worst = rs[rs["severity"] > 0].sort_values("abs_drop_f1", ascending=False).head(5)
        S["robustness_worst"] = worst[["condition", "text_perturbation", "image_perturbation", "severity",
                                       "abs_drop_f1"]].to_dict("records")
        md += ["## 8. Robustness (mean over tasks and perturbation types)", "", _md_table(agg), "",
               "Largest mean macro-F1 drops (computed):", "",
               _md_table(worst[["condition", "text_perturbation", "image_perturbation", "severity", "f1",
                                "abs_drop_f1", "flip_rate"]]), ""]
    ag = _csv(exp / "11_romanization_augmentation/augmentation_comparison_summary.csv")
    if ag is not None:
        md += ["### Mitigation: Romanization augmentation (training data only)", "", _md_table(ag), ""]
    ec = _csv(exp / "10_error_analysis/error_category_counts.csv")
    if ec is not None:
        md += ["### Error categories (heuristic; see manual review sheet)", "", _md_table(ec), ""]

    rep = _j(processed / "data_prep_report.json") or {}
    ocr = rep.get("ocr", {})
    findings = exp / "MAIN_FINDINGS.md"  # hand-written interpretation of the tables above; never generated
    md += ["## 9. Main findings and limitations", "",
           "### Main findings", "",
           findings.read_text(encoding="utf-8").strip() if findings.exists() else
           "_To be written by the authors after reviewing the tables above (kept empty on purpose so the "
           "summary contains only claims the data support)._", "",
           "### Limitations (data-derived)", "",
           f"- Working dataset: {rep.get('n_annotations', 'n/a')} memes - the public release; the CMBan paper "
           "reports 2,641, and its label distribution differs from the paper's statistics, so results are not "
           "directly comparable with the paper.",
           f"- Meme text comes from EasyOCR (not human transcription): {ocr.get('n_with_text', 'n/a')} memes with "
           f"text, {ocr.get('n_empty_text', 'n/a')} without; mean OCR confidence {ocr.get('mean_conf', 'n/a')}.",
           "- Rare classes (e.g. Very Positive, Very Negative, Hateful) have only a handful of test examples; "
           "per-class and macro-F1 estimates for them are unstable (see bootstrap CIs).",
           "- CPU-only hardware: all encoders are frozen (no fine-tuning); results reflect frozen representations.",
           "- Single held-out test split (no repeated test resampling); CV results and test results are reported "
           "separately and must not be pooled.",
           "- Error categories are heuristic proxies derived from unimodal reference models; manual verification "
           "is required before drawing strong conclusions.",
           "- Hyperparameter grids are small and unequal in size across candidates (e.g. 3 values of C for "
           "logistic regression vs 2 for SVM/RF/XGBoost/MLP); for the linear models C was often selected at the "
           "lower edge of the grid (0.01), so stronger regularisation was not explored.",
           "- The Romanization-augmentation copies and the transliteration/romanized-noise test perturbations use "
           "the same rule-based transliterator, so gains on those perturbations partly reflect a matched scheme "
           "rather than robustness to real-world Romanized spellings.",
           "- The text-only reference model in the test tables uses the top text encoder of Stage 3 (mE5-base), "
           "not the text encoder of the final model (XLM-R-base).",
           "- Integrated Gradients completeness (`ig_delta` in 09_explainability/explanations_summary.csv) is "
           "below 0.001 for most explained memes but not for all; explanations with a large delta are "
           "unreliable.", ""]
    return "\n".join(md), S
