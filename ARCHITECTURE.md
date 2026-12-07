# ToonSense — architecture

ToonSense classifies Bangla–English code-mixed cartoon memes from the CMBan dataset on five single-label
tasks: humour (3 classes), sarcasm (3), offensive (3), motivational (2) and overall sentiment (5).
The model combines frozen pretrained text and image encoders. This document explains how the code is
organised, how data flows through the pipeline, and how to reproduce every result.

Results are summarised in [experiments/SUMMARY.md](experiments/SUMMARY.md) and collected in
`experiments/ToonSense_results.xlsx`.

---

## 1. Ground rules the code enforces

| Rule | Where it is enforced |
|---|---|
| Original data is read-only (`images/`, the annotation `.xlsx`). | `labels.py` and `image_prep.py` only read; all outputs go to `data/processed/`, `cache/` or `experiments/`. |
| Model selection uses train + validation ("dev") only. | `data.assert_no_test()` raises if a test row reaches a fitting or selection step; `probe.cv_folds()` and `classifiers.cv_splits()` build folds from dev rows only. |
| The test split is evaluated once, after the final configuration is fixed. | `run_stage8.py --part test` refuses to overwrite existing test results unless `--force-retest` is given. |
| Encoders are frozen; embeddings are computed once and cached. | `features.py` reuses a cache entry only when its ids and input fingerprint match. |
| Every result is reproducible. | One seed (`configs/default.yaml`, `seed: 42`), CV seeds `[42, 43, 44]`, deterministic perturbations keyed on (meme, type, severity), and a `config.json` written next to every stage's results. |
| Reports contain only computed numbers. | `summary.py` and `excel_export.py` read saved CSV/JSON; the interpretation lives in a separate hand-written file, `experiments/MAIN_FINDINGS.md`. |

---

## 2. Pipeline overview

```
 images/ + cmban_labels_full111 (1).xlsx                     (original data, read-only)
        │
        ▼
 Stage 2  OCR + data preparation ──────────────► data/processed/
        │   run_ocr.py → tune_ocr_filter.py → prepare_data.py   (text, labels, splits, CV folds)
        ▼
 Stage 3  Feature extraction (11 frozen encoders) ─► cache/embeddings/{text,image}/
        │   extract_features.py
        ▼
 Stage 3–4 Encoder comparison (linear probe, CV) ─► experiments/01_text_encoders, 02_image_encoders
        │   run_encoder_comparison.py                (top-3 text, top-3 image)
        ▼
 Stage 5  9 text × image pairs, Concat-LR ───────► experiments/03_multimodal_pairs   (best pair)
 Stage 6  5 fusion strategies on the best pair ──► experiments/04_fusion_strategies (best fusion)
 Stage 7  5 classifiers on the fused representation ► experiments/05_classifiers
        │   run_multimodal_stage.py --stage pairs|fusion|classifiers
        │                                          └► experiments/06_final_model/final_model_config.json
        ▼
 Stage 8  run_stage8.py --part …
          test        one-time test evaluation ──► experiments/07_test_evaluation
          robustness  perturbed test copies ────► experiments/08_robustness
          explain     IG + Grad-CAM/Grad-CAM++ ─► experiments/09_explainability
          errors      error categories + tests ─► experiments/10_error_analysis
          augment     Romanization augmentation ► experiments/11_romanization_augmentation
          summary     report + workbook ────────► experiments/SUMMARY.md, summary.json,
                                                  ToonSense_results.xlsx
```

Each stage reads the previous stage's selection file (`top3.json`, `selection.json` or
`final_model_config.json`) and refuses to run if it is missing.

---

## 3. Directory layout

```
configs/default.yaml        all paths, seeds, OCR thresholds, split sizes, hyperparameter grids, task classes
toonsense/                  library code (imported by scripts; no side effects on import)
  encoders/                 frozen text and image encoders behind one interface
scripts/                    command-line entry points, one per stage
tests/                      pytest suite (synthetic data; no model downloads needed)
data/processed/             generated dataset: OCR cache, processed CSV, splits, data reports
cache/                      model weights (hf/, torch/, easyocr/) and embeddings/ (feature cache)
experiments/01…11/          results per stage: CSV tables, JSON selections, figures/ (PNG + PDF)
logs/                       stdout logs of the long runs
```

---

## 4. Modules (`toonsense/`)

### Data and preprocessing
| Module | Responsibility |
|---|---|
| `config.py` | `load_config()` resolves paths against the project root; `setup_cache_dirs()` points the Hugging Face, torch and EasyOCR caches at `cache/` (call it **before** importing `transformers`); `set_seed()`. |
| `labels.py` | Loads the annotation sheet, normalises label spellings (e.g. the single `Sarcastic` value → `Little Sarcastic`) and language tags, assigns a language group (Bangla, English, Banglish/Romanized, Code-mixed, Unspecified), encodes labels as `y_<task>`, and logs every change. |
| `image_prep.py` | Loads images as RGB (transparency composited on white), pads to a white square (never centre-crops, so captions are kept), resizes. |
| `ocr.py` | EasyOCR with one text detector and two recognisers per box (Bangla+English and English-only); resumable JSONL cache in original image coordinates. |
| `text_prep.py` | Turns raw detections into meme text: picks the better reading per box, filters by per-script confidence and letter count, restores reading order, normalises Unicode (NFC; emojis kept). |
| `splits.py` | Iterative multi-label stratification (Sechidis et al., 2011) over all five tasks plus language group and meme type: 70/10/20 train/val/test, plus 5 CV folds per seed on the dev rows. |
| `data.py` | `load_processed()` (refuses incomplete OCR), `task_labels()`, `dev_mask()`, and the leakage guard `assert_no_test()`. |

### Features and selection
| Module | Responsibility |
|---|---|
| `encoders/text.py` | Six multilingual text encoders (XLM-R base/large, mBERT, BanglaBERT with its official normaliser, LaBSE, mE5-base). Mean pooling, except LaBSE (pooler output); max 128 tokens. Also a differentiable path from word embeddings to features, used by Integrated Gradients. |
| `encoders/image.py` | Five image encoders (CLIP ViT-B/32, B/16, L/14; DINOv2-base; ResNet-50). `forward_with_activations()` returns the features, the activation tensor on the gradient path, and a reshape-to-grid function used by Grad-CAM. |
| `features.py` | Batch extraction with timing, and the embedding cache (`cache/embeddings/<modality>/<encoder>.npz` + `.json` with metadata and input fingerprint). |
| `metrics.py` | One definition of accuracy, macro precision/recall/F1 (over all classes of the task) and confusion matrices, used everywhere. |
| `probe.py` | Linear-probe protocol for comparing encoders: StandardScaler → class-balanced logistic regression, C chosen per task by CV; majority and stratified dummy baselines. |
| `comparison.py` | Stage 3–4 runner: CV + train→val hold-out for every encoder, ranking by mean CV macro-F1, top-k selection, tables and figures. |
| `cvrun.py` | Generic cross-validated comparison of candidate models with per-task hyperparameter selection (shared by Stages 5–7). |
| `fusion.py` | Five fusion strategies behind one interface: `concat_lr`, `concat_mlp`, `gmu` (gated multimodal unit), `bilinear` (low-rank MLB) and `late` (averaged per-modality probabilities). Neural fusions use AdamW, class-weighted loss and early stopping on an inner split of the **training** rows. `Representation` is the fused input that Stage 7 classifiers see. |
| `classifiers.py` | Five classifiers on the fused representation: logistic regression, SVM (sigmoid-calibrated), random forest, XGBoost, MLP. All return probabilities over every class of the task, including classes absent from a training fold. |
| `stages.py` | Runners for Stages 5, 6 and 7; each selects on dev-only CV macro-F1 (mean of the five tasks) and writes a uniform set of artefacts. Stage 7 writes the final configuration. |
| `final_model.py` | `FinalModel`: the selected configuration refit on all dev rows, one model per task. It predicts from any (text, image) features, so perturbed inputs use the same model, and exposes a differentiable path for explanations when the classifier allows it. |

### Stage 8 (evaluation and analysis)
| Module | Responsibility |
|---|---|
| `evaluation.py` | Test metrics per task, per class and per language group, 95% bootstrap CIs, plus text-only and image-only reference models. |
| `perturb_text.py` | Five text perturbations at severities 1–3: transliteration to Roman script, Romanized spelling noise, Bangla spelling variation, Bangla↔English code-mixing, emoji insertion. Rule-based and deterministic. |
| `perturb_image.py` | Six image perturbations at severities 1–3: blur, crop, downsampling, JPEG compression, blacking out OCR text boxes, grey rectangles placed away from text boxes where possible. |
| `robustness.py` | Encodes perturbed test copies (cached under `cache/embeddings/perturbed/`) and evaluates four conditions: original; text perturbed; image perturbed; both. Reports absolute and relative drops, flip rates and language-group breakdowns. |
| `explain.py` | Integrated Gradients on text (pad-embedding baseline, completeness delta reported), Grad-CAM and Grad-CAM++ on image patch activations, both through the **actual** final model; occlusion fallback for non-differentiable classifiers. Figure rendering uses a font with Bangla glyphs. |
| `error_analysis.py` | Assigns each test error to one of five heuristic categories (OCR-related, cross-modal, linguistic, visual, contextual/cultural) using the unimodal reference models; chi-square association tests; a sample for manual review. |
| `augment.py` | Mitigation experiment: Romanized copies of dev memes only, final configuration retrained without re-tuning, compared on clean and perturbed test data. |
| `reporting.py` | Static figures (PNG + PDF, 300 dpi) with a fixed palette: ranking bars, heatmaps, confusion grids, severity lines, stacked shares. |
| `summary.py` | Builds `SUMMARY.md` and `summary.json` from saved results; includes `MAIN_FINDINGS.md` if present. |
| `excel_export.py` | Builds `ToonSense_results.xlsx`: a README sheet indexing every sheet to its source file, then one sheet per CSV in pipeline order. |

---

## 5. Model-selection protocol

```
1,278 memes ── iterative stratification (seed 42) ──► train 895 │ val 128 │ test 255
                                                       └── dev (1,023) ──┘    untouched until Stage 8
dev ── 5 folds × seeds {42, 43, 44} = 15 CV runs per candidate
```

- **Criterion.** Every selection (encoders, pair, fusion, classifier, hyperparameters) uses the mean CV
  macro-F1 over the five tasks. CV was chosen over the single validation split because the validation
  split holds only 2–4 examples of the rarest classes.
- **Hyperparameters.** Chosen per task by mean CV macro-F1; ties go to the first grid value, and every
  grid lists its most regularised setting first. Grids are in `configs/default.yaml`.
- **Hold-out.** A train→val result is reported next to every CV result for reference; it is never used
  for selection.
- **Final model.** Refit on all 1,023 dev memes, then evaluated once on the 255 test memes.

Selected configuration (from `experiments/06_final_model/final_model_config.json`): XLM-R-base text
features + CLIP-L/14 image features → Concat-LR representation → logistic regression, C = 0.01 for all tasks.

---

## 6. Reproducing the results

Run from the project root. Set `PYTHONIOENCODING=utf-8` so the Windows console can print Bangla, and
`HF_HUB_DISABLE_XET=1` for downloads (the default download backend used about 2.4 GB of RAM on this
machine). After the models are downloaded, `HF_HUB_OFFLINE=1` prevents network calls.

| Step | Command | Measured time (CPU laptop) |
|---|---|---|
| Download model weights (~11 GB into `cache/`) | `python scripts/download_models.py` | network-bound |
| OCR all images (resumable) | `python scripts/run_ocr.py` | ~10 s per image, ~3.5 h total |
| Tune OCR confidence thresholds (train split only) | `python scripts/tune_ocr_filter.py` — copy the recommendation into `configs/default.yaml` | seconds |
| Build processed dataset and splits | `python scripts/prepare_data.py` | seconds |
| Extract features | `python scripts/extract_features.py --modality text` then `--modality image` | ~17 min text, ~40 min image |
| Compare encoders (Stages 3–4) | `python scripts/run_encoder_comparison.py --modality text` then `--modality image` | minutes |
| Stage 5 pairs | `python scripts/run_multimodal_stage.py --stage pairs` | ~8 min |
| Stage 6 fusion | `python scripts/run_multimodal_stage.py --stage fusion` | ~14 min |
| Stage 7 classifiers | `python scripts/run_multimodal_stage.py --stage classifiers` | ~2 h |
| Stage 8 (all parts) | `python scripts/run_stage8.py --part all` (or one `--part` at a time) | robustness is the longest part (CLIP-L/14 re-encodes 18 perturbed versions of the test set) |
| Tests | `python -m pytest -q tests` | ~1 min |

Smoke test before a long run: `python scripts/extract_features.py --modality image --limit 16 --smoke`
(writes to `cache/embeddings_smoke/`, never to the real cache).

### Environment used
Python 3.14.3, torch 2.14.0 (CPU), transformers 5.15.1, scikit-learn 1.9.0, pandas 3.0.3, numpy 2.5.1,
EasyOCR 1.7.2, xgboost 3.4.1, openpyxl 3.1.5, csebuetnlp normalizer 0.0.1 (for BanglaBERT).
Hardware: CPU only, 7.7 GB RAM; only one encoder is kept in memory at a time.

---

## 7. Extending the pipeline

- **New encoder.** Add an entry to `TEXT_ENCODERS` (`encoders/text.py`) or `IMAGE_ENCODERS`
  (`encoders/image.py`), add its weights to `scripts/download_models.py`, then re-run extraction and
  comparison. The cache picks up only the new encoder.
- **New fusion strategy or classifier.** Implement the shared interface (`fit` / `predict_proba` /
  `transform` in `fusion.py`; `fit` / `predict_proba` in `classifiers.py`) and add a grid to
  `configs/default.yaml`. For explanations to work without the occlusion fallback, also provide a
  `torch_proba` path.
- **New perturbation.** Add a function to `perturb_text.py` or `perturb_image.py`. It must be
  deterministic in (meme, type, severity) and must never write to `images/`.
- **Changing OCR post-processing.** Edit thresholds in `configs/default.yaml` and re-run
  `prepare_data.py`. Text features are recomputed automatically because the cache fingerprint includes
  the text.

---

## 8. Known limitations of the design

- The public CMBan release has 1,278 memes (the paper reports 2,641) and no text; text comes from OCR,
  whose character error rate has not been measured (`data/processed/ocr_review_sample.csv` is prepared
  for manual transcription).
- Encoders are frozen (CPU-only hardware); results reflect frozen representations, not fine-tuning.
- Hyperparameter grids are small and differ in size between candidates.
- Error categories are rule-based proxies and need manual verification
  (`experiments/10_error_analysis/manual_review_sample.csv`).
- The augmentation and the transliteration test perturbation share one transliterator, so the measured
  gain is an upper bound.
