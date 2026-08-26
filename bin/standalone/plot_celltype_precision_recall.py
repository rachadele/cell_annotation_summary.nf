#!/usr/bin/env python3
"""Exploration: precision vs recall per cell type at cutoff=0, no invented
thresholds. Reads label_cutoff_summary.tsv + study_variance_summary.tsv
directly from the three_classifier run dirs on feature/integrate-scvi-knn.

One dot per cell type (averaged across reference, subsample_ref), colored
by cell type. Rows = classifier, columns = taxonomy level, ordered
subclass -> global (finest first).
"""

import argparse
import itertools
import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

plt.rc("font", size=11)
plt.rc("axes", titlesize=12)
plt.rc("axes", labelsize=12)
plt.rc("legend", fontsize=8)
plt.rc("figure", titlesize=14)

KEY_ORDER = ["subclass", "class", "family", "global"]
METHOD_ORDER = ["scvi_rf", "scvi_knn", "seurat"]

BASE = "/space/grp/rschwartz/rschwartz/evaluation_summary.nf-worktrees/integrate-scvi-knn"

ORGANISMS = {
    "mus_musculus": {
        "lcs": f"{BASE}/2024-07-01/mus_musculus_three_classifier/100/dataset_id/SCT/gap_false/cutoff_plots/label_f1_plots/label_cutoff_summary.tsv",
        "sv": f"{BASE}/2024-07-01/mus_musculus_three_classifier/100/dataset_id/SCT/gap_false/study_variance/study_variance/study_variance_summary.tsv",
    },
    "homo_sapiens": {
        "lcs": f"{BASE}/2024-07-01/homo_sapiens_three_classifier/50/dataset_id/SCT/gap_false/cutoff_plots/label_f1_plots/label_cutoff_summary.tsv",
        "sv": f"{BASE}/2024-07-01/homo_sapiens_three_classifier/50/dataset_id/SCT/gap_false/study_variance/study_variance/study_variance_summary.tsv",
    },
}

JOIN_KEYS = ["label", "key", "method", "reference", "subsample_ref"]
GROUP_KEYS = ["method", "key", "label"]


def build_table(organism, paths):
    lcs = pd.read_csv(paths["lcs"], sep="\t")
    sv = pd.read_csv(paths["sv"], sep="\t")

    lcs = lcs[lcs["cutoff"] == 0.0]
    sv = sv[sv["cutoff"] == 0.0]

    merged = lcs.merge(
        sv[JOIN_KEYS + ["std_f1", "n_studies"]],
        on=JOIN_KEYS,
        how="left",
    )

    # average across reference, subsample_ref -> one row per method x cell type
    agg = (
        merged.groupby(GROUP_KEYS)
        .agg(
            precision_mean=("precision_mean", "mean"),
            recall_mean=("recall_mean", "mean"),
            f1_mean=("f1_score_mean", "mean"),
            std_f1_mean=("std_f1", "mean"),
            n_studies=("n_studies", "min"),
        )
        .reset_index()
    )
    agg.insert(0, "organism", organism)
    return agg


def label_colors(labels):
    palette = list(
        itertools.chain(
            plt.get_cmap("tab20").colors,
            plt.get_cmap("tab20b").colors,
            plt.get_cmap("tab20c").colors,
        )
    )
    labels = sorted(labels)
    return {lab: palette[i % len(palette)] for i, lab in enumerate(labels)}


def plot_organism(df, organism, outdir):
    colors = label_colors(df["label"].unique())
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]

    fig, axes = plt.subplots(
        len(methods), 4, figsize=(24, 5.0 * len(methods)),
        sharex=True, sharey=True, squeeze=False,
    )
    for row, method in enumerate(methods):
        for col, key in enumerate(KEY_ORDER):
            ax = axes[row][col]
            sub = df[(df["method"] == method) & (df["key"] == key)]
            for _, r in sub.iterrows():
                size = 30 + 400 * (0 if pd.isna(r["std_f1_mean"]) else min(max(r["std_f1_mean"], 0), 1))
                ax.scatter(
                    r["precision_mean"], r["recall_mean"],
                    s=size, color=colors[r["label"]], alpha=0.7,
                    edgecolor="white", linewidth=0.5,
                )
            ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8, zorder=0)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            if row == 0:
                ax.set_title(key)
            if col == 0:
                ax.set_ylabel(f"{method}\nrecall")
            if row == len(methods) - 1:
                ax.set_xlabel("precision")

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=c, label=lab, markersize=7)
        for lab, c in colors.items()
    ]
    fig.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5),
        ncol=1 + len(handles) // 25, frameon=False, title="cell type",
    )
    fig.suptitle(f"{organism} — precision vs recall per cell type x classifier, cutoff=0\n(point size = std F1 across studies, averaged across reference/subsample_ref)")
    fig.tight_layout(rect=[0, 0, 0.85, 1])
    path = os.path.join(outdir, f"{organism}_precision_recall.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outdir",
        default=f"{BASE}/post-hoc-figures/celltype_precision_recall",
    )
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    tables = []
    for organism, paths in ORGANISMS.items():
        df = build_table(organism, paths)
        tables.append(df)
        png = plot_organism(df, organism, args.outdir)
        print(f"{organism}: wrote {png} ({len(df)} rows)")

    combined = pd.concat(tables, ignore_index=True)
    tsv_path = os.path.join(args.outdir, "celltype_precision_recall_summary.tsv")
    combined.to_csv(tsv_path, sep="\t", index=False)
    print(f"wrote {tsv_path} ({len(combined)} rows)")


if __name__ == "__main__":
    main()
