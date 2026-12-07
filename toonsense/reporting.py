"""Publication figures (matplotlib, static PNG + PDF).

Colour roles: selected items = blue (#257de0), others = neutral grey, reference baselines = dashed
dark-grey line; magnitudes in heatmaps = single-hue sequential (Blues). Text stays in text inks.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SELECTED = "#257de0"
OTHER = "#b8b8b8"
TEXT = "#191919"
TEXT2 = "#666666"
REF = "#444444"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def ranking_bar(ranking: pd.DataFrame, top_k: int, out: Path, title: str, baseline: float | None = None,
                value="cv_f1_mean", err="cv_f1_std", label_col="encoder"):
    """Horizontal bars, best at top; top_k highlighted; mean +/- std error bars; optional baseline line."""
    r = ranking.sort_values(value, ascending=True)
    selected = set(ranking.sort_values(value, ascending=False)[label_col].head(top_k))
    colors = [SELECTED if e in selected else OTHER for e in r[label_col]]
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(r) + 1.0))
    ax.barh(r[label_col].astype(str), r[value], xerr=r[err], color=colors, height=0.6,
            error_kw={"elinewidth": 1, "capsize": 2, "ecolor": TEXT2})
    for y, (v, s) in enumerate(zip(r[value], r[err])):
        ax.text(v + s + 0.005, y, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
    if baseline is not None:
        ax.axvline(baseline, color=REF, ls="--", lw=1)
        ax.text(baseline, len(r) - 0.4, " majority baseline", fontsize=7, color=TEXT2, va="bottom")
    ax.set_xlabel("Macro-F1 (mean over 5 tasks; CV mean ± std)")
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(r[value] + r[err]) * 1.18)
    _save(fig, out)


def confusion_grid(cms: dict, class_names: dict, out: Path, title: str):
    """One panel per task: counts printed, colour = row-normalised (recall) share, single-hue Blues."""
    import numpy as np

    tasks = list(cms)
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks), 3.6))
    for ax, t in zip(np.atleast_1d(axes), tasks):
        cm = cms[t]
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        names = [n.replace(" ", "\n") for n in class_names[t]]
        ax.set_xticks(range(len(names)), names, fontsize=6.5, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names, fontsize=6.5)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else TEXT)
        ax.set_title(t, fontsize=9, color=TEXT)
        ax.set_xlabel("predicted", fontsize=7, color=TEXT2)
        ax.set_ylabel("true", fontsize=7, color=TEXT2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    _save(fig, out)


# fixed categorical order (validated reference palette, light mode) - colour follows the entity
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def severity_lines(df: pd.DataFrame, out: Path, title: str, panel_col: str, series_col: str, value="f1",
                   baseline: float | None = None, ylabel="Macro-F1 (mean of 5 tasks)"):
    """Small multiples (one panel per panel_col value), one line per series, x = severity 0..3."""
    panels = list(dict.fromkeys(df[panel_col]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.4), sharey=True)
    for ax, pnl in zip(np.atleast_1d(axes) if len(panels) > 1 else [axes], panels):
        d = df[df[panel_col] == pnl]
        for k, s in enumerate(dict.fromkeys(d[series_col])):
            ds = d[d[series_col] == s].sort_values("severity")
            xs, ys = [0] + ds["severity"].tolist(), ([baseline] if baseline is not None else [np.nan]) + ds[value].tolist()
            c = CATEGORICAL[k % len(CATEGORICAL)]
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=4, label=s)
        ax.set_xticks([0, 1, 2, 3], ["orig", "1", "2", "3"])
        ax.set_xlabel("perturbation severity", color=TEXT2)
        ax.set_title(pnl, loc="left", fontsize=9, color=TEXT)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_xlim(-0.2, 3.2)
        # one legend PER panel: series differ between panels, so a shared legend would mislabel colours
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, frameon=False)
    (np.atleast_1d(axes)[0] if len(panels) > 1 else axes).set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    _save(fig, out)


def stacked_share_bars(counts: pd.DataFrame, index_col: str, categories: list[str], out: Path, title: str):
    """Horizontal 100%-stacked bars (share of each category per row), fixed categorical order,
    white gaps between segments, legend always shown."""
    d = counts.set_index(index_col)[categories]
    share = d.div(d.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(d) + 1.4))
    left = np.zeros(len(d))
    for k, c in enumerate(categories):
        ax.barh(d.index.astype(str), share[c], left=left, color=CATEGORICAL[k], height=0.6, label=c,
                edgecolor="white", linewidth=2)
        left += share[c].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of errors", color=TEXT2)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=3, fontsize=7, frameon=False)
    _save(fig, out)


def task_heatmap(summary: pd.DataFrame, out: Path, title: str, order: list[str] | None = None,
                 value="f1_mean", label_col="encoder", cbar_label="Macro-F1 (CV mean)"):
    """Encoder x task heatmap of CV macro-F1 with values printed in each cell."""
    piv = summary.pivot(index=label_col, columns="task", values=value)
    if order:
        piv = piv.loc[[o for o in order if o in piv.index]]
    fig, ax = plt.subplots(figsize=(1.0 * piv.shape[1] + 2.2, 0.42 * piv.shape[0] + 1.2))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=max(0.01, piv.to_numpy().max()))
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    vmax = piv.to_numpy().max()
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.6 * vmax else TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar_label, color=TEXT2)
    _save(fig, out)
