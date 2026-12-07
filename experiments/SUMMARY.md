# ToonSense - experiment summary

_Generated from saved results by `scripts/run_stage8.py --part summary`. Selection used dev-only cross-validation; the test split was used once, in Stage 8._

## 1-2. Encoder comparison (5-fold x 3-seed CV on train+val, linear probe)

**Best text encoder:** `me5_base` - top-3: me5_base, xlmr_base, xlmr_large

| rank | encoder | cv_f1_mean | cv_f1_std | holdout_val_f1_mean | inference_ms_per_sample |
|---|---|---|---|---|---|
| 1 | me5_base | 0.434 | 0.016 | 0.447 | 80.180 |
| 2 | xlmr_base | 0.431 | 0.014 | 0.440 | 81.120 |
| 3 | xlmr_large | 0.425 | 0.019 | 0.427 | 383.740 |
| 4 | banglabert | 0.424 | 0.009 | 0.432 | 71.740 |
| 5 | mbert | 0.416 | 0.011 | 0.401 | 92.930 |
| 6 | labse | 0.411 | 0.021 | 0.402 | 71.910 |

**Best image encoder:** `clip_l14` - top-3: clip_l14, clip_b16, clip_b32

| rank | encoder | cv_f1_mean | cv_f1_std | holdout_val_f1_mean | inference_ms_per_sample |
|---|---|---|---|---|---|
| 1 | clip_l14 | 0.474 | 0.019 | 0.465 | 1275.550 |
| 2 | clip_b16 | 0.468 | 0.013 | 0.476 | 218.160 |
| 3 | clip_b32 | 0.449 | 0.020 | 0.433 | 65.440 |
| 4 | dinov2_base | 0.442 | 0.017 | 0.447 | 255.810 |
| 5 | resnet50 | 0.422 | 0.014 | 0.451 | 68.580 |

## 3. Best of the nine encoder combinations (Concat-LR)

**Best pair:** `xlmr_base + clip_l14`

| rank | pair | cv_f1_mean | cv_f1_std | holdout_val_f1_mean | total_inference_ms_per_sample |
|---|---|---|---|---|---|
| 1 | xlmr_base + clip_l14 | 0.480 | 0.015 | 0.495 | 1356.683 |
| 2 | me5_base + clip_b16 | 0.476 | 0.018 | 0.450 | 298.351 |
| 3 | xlmr_base + clip_b16 | 0.474 | 0.013 | 0.462 | 299.291 |
| 4 | me5_base + clip_l14 | 0.472 | 0.016 | 0.476 | 1355.741 |
| 5 | xlmr_large + clip_l14 | 0.470 | 0.017 | 0.487 | 1659.304 |
| 6 | me5_base + clip_b32 | 0.466 | 0.021 | 0.477 | 145.631 |
| 7 | xlmr_base + clip_b32 | 0.464 | 0.018 | 0.437 | 146.570 |
| 8 | xlmr_large + clip_b16 | 0.460 | 0.016 | 0.431 | 601.911 |
| 9 | xlmr_large + clip_b32 | 0.457 | 0.021 | 0.450 | 449.191 |

## 4. Best fusion strategy

**Best fusion:** `concat_lr`

| rank | fusion | cv_f1_mean | cv_f1_std | holdout_val_f1_mean |
|---|---|---|---|---|
| 1 | concat_lr | 0.480 | 0.015 | 0.495 |
| 2 | late | 0.476 | 0.019 | 0.475 |
| 3 | gmu | 0.443 | 0.022 | 0.435 |
| 4 | concat_mlp | 0.440 | 0.020 | 0.416 |
| 5 | bilinear | 0.399 | 0.019 | 0.387 |

## 5. Best classifier

**Best classifier:** `logreg`

| rank | classifier | cv_f1_mean | cv_f1_std | holdout_val_f1_mean |
|---|---|---|---|---|
| 1 | logreg | 0.480 | 0.015 | 0.495 |
| 2 | mlp | 0.440 | 0.020 | 0.416 |
| 3 | xgboost | 0.438 | 0.019 | 0.431 |
| 4 | rf | 0.408 | 0.019 | 0.422 |
| 5 | svm | 0.396 | 0.015 | 0.412 |

## 6. Final model configuration

```json
{
  "text_encoder": "xlmr_base",
  "image_encoder": "clip_l14",
  "fusion": "concat_lr",
  "fusion_hyperparameters_per_task": {
    "humour": {
      "C": 0.01
    },
    "motivational": {
      "C": 0.01
    },
    "offensive": {
      "C": 0.01
    },
    "overall": {
      "C": 0.01
    },
    "sarcasm": {
      "C": 0.01
    }
  },
  "classifier": "logreg",
  "classifier_hyperparameters_per_task": {
    "humour": {
      "C": 0.01
    },
    "sarcasm": {
      "C": 0.01
    },
    "offensive": {
      "C": 0.01
    },
    "motivational": {
      "C": 0.01
    },
    "overall": {
      "C": 0.01
    }
  },
  "selection_cv_f1": 0.4799,
  "selection_cv_f1_std": 0.015,
  "status": "selected on dev only - NOT yet evaluated on the test split (Stage 8)"
}
```

## 7. Original evaluation (held-out test split, used once)

| model | task | accuracy | precision | recall | f1 | f1_ci_low | f1_ci_high | n_test |
|---|---|---|---|---|---|---|---|---|
| final_model | humour | 0.753 | 0.593 | 0.626 | 0.607 | 0.527 | 0.684 | 255 |
| final_model | sarcasm | 0.557 | 0.463 | 0.462 | 0.462 | 0.401 | 0.520 | 255 |
| final_model | offensive | 0.765 | 0.546 | 0.502 | 0.518 | 0.374 | 0.620 | 255 |
| final_model | motivational | 0.878 | 0.527 | 0.523 | 0.525 | 0.463 | 0.607 | 255 |
| final_model | overall | 0.569 | 0.254 | 0.271 | 0.260 | 0.219 | 0.302 | 255 |
| text_only_me5_base | humour | 0.639 | 0.481 | 0.529 | 0.494 | 0.420 | 0.565 | 255 |
| text_only_me5_base | sarcasm | 0.541 | 0.458 | 0.458 | 0.457 | 0.392 | 0.518 | 255 |
| text_only_me5_base | offensive | 0.745 | 0.365 | 0.380 | 0.371 | 0.324 | 0.420 | 255 |
| text_only_me5_base | motivational | 0.871 | 0.574 | 0.591 | 0.581 | 0.490 | 0.662 | 255 |
| text_only_me5_base | overall | 0.494 | 0.214 | 0.202 | 0.208 | 0.167 | 0.251 | 255 |
| image_only_clip_l14 | humour | 0.737 | 0.566 | 0.604 | 0.581 | 0.499 | 0.661 | 255 |
| image_only_clip_l14 | sarcasm | 0.553 | 0.476 | 0.476 | 0.474 | 0.412 | 0.535 | 255 |
| image_only_clip_l14 | offensive | 0.741 | 0.485 | 0.512 | 0.488 | 0.376 | 0.583 | 255 |
| image_only_clip_l14 | motivational | 0.867 | 0.537 | 0.541 | 0.539 | 0.465 | 0.628 | 255 |
| image_only_clip_l14 | overall | 0.573 | 0.241 | 0.247 | 0.242 | 0.201 | 0.284 | 255 |

Mean macro-F1 over tasks (final model): **0.474**. Per-class results, confusion matrices and language-group breakdown: `experiments/07_test_evaluation/`.

## 8. Robustness (mean over tasks and perturbation types)

| condition | severity | f1 | abs_drop_f1 | rel_drop_f1 | flip_rate |
|---|---|---|---|---|---|
| 1_orig_text+orig_image | 0 | 0.474 | 0.000 | 0.000 | 0.000 |
| 2_pert_text+orig_image | 1 | 0.467 | 0.007 | 0.018 | 0.067 |
| 2_pert_text+orig_image | 2 | 0.455 | 0.019 | 0.037 | 0.102 |
| 2_pert_text+orig_image | 3 | 0.450 | 0.024 | 0.050 | 0.127 |
| 3_orig_text+pert_image | 1 | 0.452 | 0.022 | 0.042 | 0.097 |
| 3_orig_text+pert_image | 2 | 0.431 | 0.043 | 0.086 | 0.164 |
| 3_orig_text+pert_image | 3 | 0.403 | 0.071 | 0.139 | 0.241 |
| 4_pert_text+pert_image | 1 | 0.446 | 0.028 | 0.055 | 0.134 |
| 4_pert_text+pert_image | 2 | 0.415 | 0.059 | 0.116 | 0.215 |
| 4_pert_text+pert_image | 3 | 0.387 | 0.087 | 0.174 | 0.281 |

Largest mean macro-F1 drops (computed):

| condition | text_perturbation | image_perturbation | severity | f1 | abs_drop_f1 | flip_rate |
|---|---|---|---|---|---|---|
| 4_pert_text+pert_image | bangla_spelling | blur | 3 | 0.228 | 0.246 | 0.589 |
| 4_pert_text+pert_image | code_mixing | blur | 3 | 0.246 | 0.228 | 0.532 |
| 3_orig_text+pert_image | none | blur | 3 | 0.248 | 0.226 | 0.533 |
| 4_pert_text+pert_image | romanized_noise | blur | 3 | 0.254 | 0.221 | 0.499 |
| 4_pert_text+pert_image | transliteration | blur | 3 | 0.256 | 0.218 | 0.527 |

### Mitigation: Romanization augmentation (training data only)

| condition | text_perturbation | severity | f1_original_model | f1_augmented_model | delta_f1 |
|---|---|---|---|---|---|
| 1_orig_text+orig_image | none | 0 | 0.474 | 0.473 | -0.001 |
| 2_pert_text+orig_image | bangla_spelling | 1 | 0.478 | 0.473 | -0.005 |
| 2_pert_text+orig_image | bangla_spelling | 2 | 0.470 | 0.472 | 0.002 |
| 2_pert_text+orig_image | bangla_spelling | 3 | 0.456 | 0.456 | 0.000 |
| 2_pert_text+orig_image | code_mixing | 1 | 0.469 | 0.474 | 0.005 |
| 2_pert_text+orig_image | code_mixing | 2 | 0.465 | 0.474 | 0.009 |
| 2_pert_text+orig_image | code_mixing | 3 | 0.464 | 0.472 | 0.008 |
| 2_pert_text+orig_image | emoji | 1 | 0.466 | 0.449 | -0.016 |
| 2_pert_text+orig_image | emoji | 2 | 0.463 | 0.452 | -0.011 |
| 2_pert_text+orig_image | emoji | 3 | 0.466 | 0.451 | -0.016 |
| 2_pert_text+orig_image | romanized_noise | 1 | 0.461 | 0.459 | -0.002 |
| 2_pert_text+orig_image | romanized_noise | 2 | 0.445 | 0.455 | 0.010 |
| 2_pert_text+orig_image | romanized_noise | 3 | 0.431 | 0.458 | 0.028 |
| 2_pert_text+orig_image | transliteration | 1 | 0.462 | 0.453 | -0.009 |
| 2_pert_text+orig_image | transliteration | 2 | 0.432 | 0.449 | 0.017 |
| 2_pert_text+orig_image | transliteration | 3 | 0.431 | 0.464 | 0.033 |

### Error categories (heuristic; see manual review sheet)

| task | ocr_related | cross_modal | linguistic | visual | contextual_cultural | total_errors |
|---|---|---|---|---|---|---|
| humour | 1 | 5 | 9 | 10 | 38 | 63 |
| motivational | 1 | 4 | 2 | 9 | 15 | 31 |
| offensive | 1 | 4 | 10 | 21 | 24 | 60 |
| overall | 2 | 12 | 16 | 31 | 49 | 110 |
| sarcasm | 3 | 12 | 13 | 24 | 61 | 113 |

## 9. Main findings and limitations

### Main findings

_Interpretation written after reviewing the saved results (2026-12-06). Every number below is copied from
the stage outputs named in brackets; CV numbers (dev only) and test numbers are kept separate._

1. **Image features carry more signal than OCR text.** In the linear-probe comparison the best image encoder
   (CLIP-L/14, CV macro-F1 0.474) beat the best text encoder (mE5-base, 0.434); all five image encoders and all
   six text encoders cleared the majority baseline (0.288). The four best text encoders lie within ~0.01 of each
   other (CV std 0.009-0.019), so their ranking is weakly separated. [01_text_encoders, 02_image_encoders]
2. **Fusion adds little over the image alone.** The best pair (XLM-R-base + CLIP-L/14, Concat-LR) reached CV
   macro-F1 0.480 vs 0.474 for CLIP-L/14 alone; on the test split the final model scored mean macro-F1 0.474 vs
   0.465 (image-only) and 0.422 (text-only), with every per-task difference to image-only inside the bootstrap
   95% CIs. [03_multimodal_pairs, 07_test_evaluation]
3. **Simple linear models win at this data size.** Concat-LR (0.480) and late fusion (0.476) beat GMU (0.443),
   Concat-MLP (0.440) and low-rank bilinear fusion (0.399); logistic regression beat MLP (0.440), XGBoost
   (0.438), random forest (0.408) and SVM (0.396). SVM and random forest collapsed to the majority class on
   some tasks (e.g. SVM on *overall*, CV F1 0.165 ± 0.000). [04_fusion_strategies, 05_classifiers]
4. **Rare classes are the main failure.** Test F1 is 0 for Very Negative (5 test memes) and Very Positive (3),
   0.114 for Motivational (19) and 0.167 for Very Sarcastic (29), while the majority classes of humour,
   offensive and motivational reach 0.84-0.93; the
   five-way *overall* task has the lowest macro-F1 (0.260). [07_test_evaluation/test_metrics_per_class.csv]
5. **Visual degradation hurts more than linguistic variation.** At severity 3, averaged over perturbation types, condition 2
   (text perturbed) lowered mean macro-F1 by 0.024 (flip rate 0.127), condition 3 (image perturbed) by 0.071
   (flip rate 0.241) and condition 4 (both) by 0.087 (flip rate 0.281). The largest single effect is Gaussian
   blur at severity 3 (drop 0.226, flip rate 0.533); among text perturbations, transliteration and romanized
   noise hurt most (drops 0.043-0.044 at severity 3, flip rates 0.17-0.19), while emoji insertion and
   code-mixing barely change macro-F1 (≤ 0.011). [08_robustness/robustness_summary.csv]
6. **Script perturbations hit Bangla-script memes, not English ones.** At severity 3, transliteration flips
   24.3% of predictions for Bangla memes, 16.1% for code-mixed and 0% for English memes (whose text has no
   Bangla to transliterate); text occlusion flips 27-40% for Bangla, Banglish and code-mixed memes vs 10.6% for
   English. Banglish/Romanized has only 7 test memes. [08_robustness/robustness_by_language_group.csv]
7. **Romanization augmentation (training data only) recovers part of the transliteration loss** without hurting
   clean performance: test macro-F1 under transliteration severity 3 rose from 0.431 to 0.464 and under
   romanized noise severity 3 from 0.431 to 0.458, while clean test F1 stayed at 0.473 (vs 0.474). It slightly
   worsened robustness to emoji insertion (−0.011 to −0.016). Because the augmentation and the perturbations
   share one transliterator, this is an upper-bound estimate (see limitations).
   [11_romanization_augmentation/augmentation_comparison_summary.csv]
8. **Most errors need more than either modality alone.** Of 377 wrong (meme, task) test predictions, the
   heuristic assigns 49.6% to contextual/cultural (text-only and image-only references also wrong), 25.2% to
   visual, 13.3% to linguistic, 9.8% to cross-modal integration and 2.1% to OCR. Errors are associated with
   language group (χ² = 18.9, p = 0.0008), text presence (χ² = 15.5, p < 0.001) and text area (χ² = 19.5,
   p = 0.0002), but not with OCR confidence (p = 0.35) or image size (p = 0.79). Memes without OCR text have the
   lowest error rate (12.7%); these are mostly *Unspecified*-language memes. The categories are proxies:
   `10_error_analysis/manual_review_sample.csv` needs manual labelling before they are cited.
   [10_error_analysis]
9. **Explanations.** Grad-CAM and Grad-CAM++ on the final model's CLIP-L/14 branch and Integrated Gradients
   (128 steps) on its XLM-R-base branch were produced for the 2 most confident correct and 2 most confident incorrect test predictions per
   task (20 in total; 6 of them have no OCR text, so only the image is explained). These are illustrative
   cases selected by confidence, not a representative sample; two of the 14 text explanations (memes 3654,
   6692) have IG completeness gaps of 0.20 and 0.07 and should not be interpreted. [09_explainability]

### Limitations (data-derived)

- Working dataset: 1278 memes - the public release; the CMBan paper reports 2,641, and its label distribution differs from the paper's statistics, so results are not directly comparable with the paper.
- Meme text comes from EasyOCR (not human transcription): 1161 memes with text, 117 without; mean OCR confidence 0.6532.
- Rare classes (e.g. Very Positive, Very Negative, Hateful) have only a handful of test examples; per-class and macro-F1 estimates for them are unstable (see bootstrap CIs).
- CPU-only hardware: all encoders are frozen (no fine-tuning); results reflect frozen representations.
- Single held-out test split (no repeated test resampling); CV results and test results are reported separately and must not be pooled.
- Error categories are heuristic proxies derived from unimodal reference models; manual verification is required before drawing strong conclusions.
- Hyperparameter grids are small and unequal in size across candidates (e.g. 3 values of C for logistic regression vs 2 for SVM/RF/XGBoost/MLP); for the linear models C was often selected at the lower edge of the grid (0.01), so stronger regularisation was not explored.
- The Romanization-augmentation copies and the transliteration/romanized-noise test perturbations use the same rule-based transliterator, so gains on those perturbations partly reflect a matched scheme rather than robustness to real-world Romanized spellings.
- The text-only reference model in the test tables uses the top text encoder of Stage 3 (mE5-base), not the text encoder of the final model (XLM-R-base).
- Integrated Gradients completeness (`ig_delta` in 09_explainability/explanations_summary.csv) is below 0.001 for most explained memes but not for all; explanations with a large delta are unreliable.
