# ToonSense

**Robust multimodal understanding of cartoon-driven Bangla–English code-mixed memes.**

ToonSense classifies memes from the public CMBan release (1,278 memes) on five tasks: humour, sarcasm,
offensiveness, motivation and overall sentiment. Meme text is extracted with EasyOCR. Text and image
features come from frozen pretrained encoders, are fused, and are classified per task. The project also
measures robustness to linguistic and visual perturbations, explains predictions, and analyses errors.

## Result at a glance

Final model, chosen with cross-validation on train + validation only: XLM-R-base (text) + CLIP-L/14
(image) → concatenation → logistic regression.

| Model | Test macro-F1 (mean of 5 tasks) |
|---|---|
| Final multimodal model | 0.474 |
| Image only (CLIP-L/14) | 0.465 |
| Text only (mE5-base) | 0.422 |

The final model's gain over image-only falls within the bootstrap 95% confidence intervals on every task.
Classes with very few test examples (e.g. Very Positive, Very Negative) are not recognised. Full results,
robustness analysis and limitations: [experiments/SUMMARY.md](experiments/SUMMARY.md).

## Where to look

| File | Contents |
|---|---|
| [experiments/SUMMARY.md](experiments/SUMMARY.md) | All results, main findings and limitations in one report |
| `experiments/ToonSense_results.xlsx` | Every result table as an Excel workbook (README sheet indexes the sources) |
| [experiments/MAIN_FINDINGS.md](experiments/MAIN_FINDINGS.md) | Interpretation of the results, with the source file of each number |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Code organisation, data flow, selection protocol, full reproduction steps |
| `experiments/01_…` to `11_…` | Per-stage CSV tables, JSON selections and figures (PNG + PDF) |

## Quick start

Requires Python 3.14 with torch (CPU is enough), transformers, scikit-learn, pandas, EasyOCR, xgboost,
openpyxl and matplotlib. The exact versions used are listed in [ARCHITECTURE.md](ARCHITECTURE.md#environment-used).

```bash
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_XET=1   # Windows Git Bash; use $env:NAME="value" in PowerShell

python scripts/download_models.py                         # ~11 GB of encoder weights into cache/
python scripts/run_ocr.py                                 # resumable; ~3.5 h on CPU
python scripts/tune_ocr_filter.py                         # copy the recommended thresholds into configs/default.yaml
python scripts/prepare_data.py                            # labels + OCR text + splits -> data/processed/
python scripts/extract_features.py --modality text
python scripts/extract_features.py --modality image
python scripts/run_encoder_comparison.py --modality text
python scripts/run_encoder_comparison.py --modality image
python scripts/run_multimodal_stage.py --stage pairs
python scripts/run_multimodal_stage.py --stage fusion
python scripts/run_multimodal_stage.py --stage classifiers
python scripts/run_stage8.py --part all                   # test, robustness, explainability, errors, augmentation, summary

python -m pytest -q tests                                 # test suite, ~1 min
```

All settings (paths, seeds, OCR thresholds, split sizes, hyperparameter grids) are in
`configs/default.yaml`. The original data (`images/` and the annotation spreadsheet) is only ever read.

## Data note

The CMBan paper reports 2,641 memes with transcribed text; the public release contains 1,278 labelled
images and no text. Results here are therefore not directly comparable with the paper's.
