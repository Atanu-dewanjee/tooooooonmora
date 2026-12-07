"""One Excel workbook of all results (experiments/ToonSense_results.xlsx), built ONLY from the saved CSV/JSON.

Sheet order = pipeline order; a README sheet maps every sheet to its source file, so the workbook can always be
traced back to (and regenerated from) the CSVs, which remain the primary outputs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

# data-prep tables (data/processed) - shown first
PROCESSED = [
    ("cmban_processed.csv", "dataset with OCR text, labels, split and CV folds"),
    ("split_distribution.csv", "class distribution per split"),
    ("ocr_summary.csv", "OCR coverage/confidence by annotated language group"),
    ("ocr_filter_grid.csv", "OCR confidence-threshold grid (train split only)"),
    ("label_changes.csv", "label normalisation log"),
    ("image_validation.csv", "image file checks"),
    ("ocr_review_sample.csv", "OCR manual-review sample (manual_transcription to be filled in)"),
]
ABBREV = [("test_predictions_with_error_categories", "errors_per_prediction"), ("augmentation_comparison", "aug"),
          ("romanized_training_copies", "romanized_copies"), ("perturbation_change_rates", "change_rates"),
          ("gmu_gate_by_language_group_val", "gmu_gate_by_lang_val"), ("test_metrics_", "test_"),
          ("by_language_group", "by_lang"), ("error_category", "errcat"), ("robustness_", "rob_"),
          ("class_distribution_by_split", "class_dist_by_split"), ("cv_summary_per_task", "cv_per_task"),
          ("holdout_val_per_task", "holdout_val"), ("baselines_cv_per_task", "baselines_cv"),
          ("perturbed_test_texts", "perturbed_texts"), ("best_pair_vs_unimodal", "best_vs_unimodal")]
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sheet_name(prefix: str, stem: str, used: set[str]) -> str:
    for a, b in ABBREV:
        stem = stem.replace(a, b)
    base = f"{prefix} {stem}"[:31]
    name, k = base, 2
    while name.lower() in used:
        name = f"{base[:28]}~{k}"
        k += 1
    used.add(name.lower())
    return name


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == object or pd.api.types.is_string_dtype(d[c]):
            d[c] = d[c].map(lambda v: _ILLEGAL.sub("", v)[:32000] if isinstance(v, str) else v)
    return d


def _flatten(obj, prefix="") -> list[tuple[str, str]]:
    if isinstance(obj, dict):
        return [kv for k, v in obj.items() for kv in _flatten(v, f"{prefix}.{k}" if prefix else str(k))]
    return [(prefix, json.dumps(obj, ensure_ascii=False) if isinstance(obj, (list, dict)) else obj)]


def collect_sheets(exp: Path, processed: Path) -> list[tuple[str, pd.DataFrame, str, str]]:
    """[(sheet, frame, source path, description)] in pipeline order."""
    exp, processed = Path(exp), Path(processed)
    used: set[str] = {"readme"}
    out = []
    for fname, desc in PROCESSED:
        p = processed / fname
        if p.exists():
            out.append((sheet_name("00", p.stem, used), pd.read_csv(p), str(p), desc))
    fc = exp / "06_final_model" / "final_model_config.json"
    for d in sorted(x for x in exp.iterdir() if x.is_dir() and re.match(r"\d\d_", x.name)):
        num = d.name[:2]
        if d.name.startswith("06") and fc.exists():
            kv = pd.DataFrame(_flatten(json.loads(fc.read_text(encoding="utf-8"))), columns=["key", "value"])
            out.append((sheet_name(num, "final_model_config", used), kv, str(fc), "selected final configuration"))
        for p in sorted(d.glob("*.csv")):
            out.append((sheet_name(num, p.stem, used), pd.read_csv(p), str(p), d.name))
    return out


def export_workbook(exp: Path, processed: Path, out_path: Path) -> Path:
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    sheets = collect_sheets(exp, processed)
    readme = pd.DataFrame([{"sheet": s, "rows": len(f), "source_file": src, "content": desc}
                           for s, f, src, desc in sheets])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        note = pd.DataFrame({"sheet": ["(generated)"], "rows": [None], "source_file": [
            "Built by toonsense/excel_export.py from the saved CSV/JSON; CSVs are the primary outputs. "
            "CV results (stages 01-05) used dev data only; the test split appears from sheet 07 on."],
            "content": [""]})
        pd.concat([note, readme]).to_excel(xw, sheet_name="README", index=False)
        for s, f, _, _ in sheets:
            _clean(f).to_excel(xw, sheet_name=s, index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for col in ws.iter_cols(min_row=2):
                for cell in col:
                    if cell.data_type == "f":  # text such as "=..." from OCR must stay text, never a formula
                        cell.data_type = "s"
                    elif isinstance(cell.value, float):
                        cell.number_format = "0.0000"
            for j, col in enumerate(ws.iter_cols(max_row=min(ws.max_row, 200)), 1):
                width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
                ws.column_dimensions[get_column_letter(j)].width = min(max(8, width + 2), 60)
    return out_path
