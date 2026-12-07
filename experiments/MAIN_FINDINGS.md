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
