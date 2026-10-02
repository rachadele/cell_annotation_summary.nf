#!/usr/bin/env python3
"""Compare per-cell-type F1 (subclass level) before vs after the census-map fixes,
one panel per classifier, restricted to the aggregated ("whole cortex") reference.

Reads label_cutoff_summary.tsv from:
  - OLD: 2024-07-01/mus_musculus_three_classifier/... (pre-fix baseline)
  - NEW: 2024-07-01/mus_musculus_census_map_fixes/...  (census-map-fixes branch)
No numbers are hardcoded; everything is pulled from these on-disk artifacts.
"""
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/space/grp/rschwartz/rschwartz/evaluation_summary.nf")
OLD_PATH = REPO_ROOT / "2024-07-01/mus_musculus_three_classifier/100/dataset_id/SCT/gap_false/cutoff_plots/label_f1_plots/label_cutoff_summary.tsv"
NEW_PATH = REPO_ROOT / "2024-07-01/mus_musculus_census_map_fixes/100/dataset_id/SCT/gap_false/cutoff_plots/label_f1_plots/label_cutoff_summary.tsv"
if not OLD_PATH.exists():
    raise SystemExit(f"{OLD_PATH} was deleted with the mus_musculus_three_classifier run; this comparison cannot be regenerated.")
OUT_DIR = REPO_ROOT / "post-hoc-figures/census_map_fixes_comparison/vs_three_classifier"
KEY = "subclass"
# The combined/all-collections reference is named differently in the two runs.
REF_OLD = "aggregated"
REF_NEW = "whole cortex"
METHODS = ["scvi_rf", "scvi_knn", "seurat"]

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.5
    use_tex: bool = False
    font_family: tuple = ("DejaVu Sans", "Helvetica", "Arial", "sans-serif")


def apply_publication_style(style: FigureStyle = None):
    style = style or FigureStyle()
    plt.rcParams.update({
        "font.size": style.font_size,
        "font.family": "sans-serif",
        "font.sans-serif": list(style.font_family),
        "axes.linewidth": style.axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "text.usetex": style.use_tex,
    })


def create_subplots(nrows=1, ncols=1, figsize=None, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    axes = np.atleast_1d(axes).flatten()
    return fig, axes


def make_grouped_bar(ax, categories, series, labels, ylabel="Value", colors=None, annotate=False):
    n_groups = len(series)
    n_cat = len(categories)
    for s in series:
        assert len(s) == n_cat, "series length must match categories"
    colors = colors or [PALETTE["blue_main"], PALETTE["green_3"], PALETTE["red_strong"],
                         PALETTE["teal"], PALETTE["violet"], PALETTE["neutral"]]
    width = 0.8 / n_groups
    x = np.arange(n_cat)
    last_bars = None
    for i, (s, lab) in enumerate(zip(series, labels)):
        offset = (i - (n_groups - 1) / 2) * width
        last_bars = ax.bar(x + offset, s, width=width, label=lab, color=colors[i % len(colors)])
        if annotate:
            annotate_bars(ax, last_bars)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    return last_bars


def annotate_bars(ax, bars, fmt="{:.2f}", fontsize=10, padding=3):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, padding), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize)


def finalize_figure(fig, out_path, formats=None, dpi=300, close=True, pad=0.05, **kwargs):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if formats is None:
        formats = [out_path.suffix.lstrip(".")] if out_path.suffix else ["png"]
    saved = []
    for fmt in formats:
        p = out_path.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=pad, **kwargs)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved


def weighted_f1_by_label(path: Path, key: str, reference: str, method: str = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    d = df[(df["key"] == key) & (df["reference"] == reference)].copy()
    if method is not None:
        d = d[d["method"] == method]
    d["weighted"] = d["f1_score_mean"] * d["n_queries"]
    g = d.groupby("label").agg(f1=("weighted", "sum"), n=("n_queries", "sum"))
    g["f1"] = g["f1"] / g["n"]
    return g


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    # Category order shared across panels: overall (all methods) delta within the aggregated reference.
    old_all = weighted_f1_by_label(OLD_PATH, KEY, REF_OLD)
    new_all = weighted_f1_by_label(NEW_PATH, KEY, REF_NEW)
    order_cmp = new_all.join(old_all, lsuffix="_new", rsuffix="_old", how="outer")
    order_cmp["delta"] = order_cmp["f1_new"] - order_cmp["f1_old"]
    order_cmp = order_cmp.dropna(subset=["f1_old", "f1_new"]).sort_values("delta")
    category_order = order_cmp.index.tolist()

    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2))
    fig, axes = create_subplots(1, 3, figsize=(24, 7), sharey=True)

    per_method_tables = {}
    labels = ["Pre-fix (mus_musculus_three_classifier)", "Post-fix (census-map-fixes)"]
    legend_handles = None
    for ax, method in zip(axes, METHODS):
        old_m = weighted_f1_by_label(OLD_PATH, KEY, REF_OLD, method=method)
        new_m = weighted_f1_by_label(NEW_PATH, KEY, REF_NEW, method=method)
        cmp = new_m.join(old_m, lsuffix="_new", rsuffix="_old", how="outer")
        cmp = cmp.reindex(category_order).dropna(subset=["f1_old", "f1_new"])
        per_method_tables[method] = cmp

        bars = make_grouped_bar(
            ax, cmp.index.tolist(), [cmp["f1_old"].tolist(), cmp["f1_new"].tolist()], labels,
            ylabel=f"Mean F1 score ({KEY} level, weighted by n queries)" if method == METHODS[0] else "",
            colors=[PALETTE["red_2"], PALETTE["blue_main"]],
            annotate=False,
        )
        ax.set_ylim(0, 1.0)
        ax.set_title(method)
        if legend_handles is None:
            legend_handles = ax.get_legend_handles_labels()

    fig.suptitle(
        f"Per-cell-type F1 before vs. after census-map fixes, by classifier\n"
        f"(reference: {REF_NEW}; Micro-PVM→Microglia remap, added OPC/L6 IT Car3 rows)",
        y=0.99,
    )
    fig.legend(*legend_handles, loc="center", bbox_to_anchor=(0.5, 0.80), ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.28, top=0.72, wspace=0.08)

    saved = finalize_figure(fig, OUT_DIR / "celltype_f1_pre_post_census_map_fixes",
                             formats=["png"], dpi=300, pad=0.15)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "key": KEY,
        "reference_old": REF_OLD,
        "reference_new": REF_NEW,
        "methods": METHODS,
        "sources": {
            "old": {"path": str(OLD_PATH), "sha256": sha256_of(OLD_PATH)},
            "new": {"path": str(NEW_PATH), "sha256": sha256_of(NEW_PATH)},
        },
        "outputs": [str(p) for p in saved],
    }
    (OUT_DIR / "celltype_f1_pre_post_census_map_fixes.manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    out_table = pd.concat(per_method_tables, names=["method"]).round(4)
    out_table.to_csv(OUT_DIR / "celltype_f1_pre_post_census_map_fixes.tsv", sep="\t")

    print(out_table)
    print("\nSaved:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
