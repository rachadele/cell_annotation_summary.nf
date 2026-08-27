#!/usr/bin/env python3
"""Exploration: precision vs recall per cell type at cutoff=0, plus a
cutoff-sensitivity ranking (F1 drop from cutoff=0 to cutoff=0.75), with no
invented thresholds. Reads label_cutoff_summary.tsv + study_variance_summary.tsv
directly from the three_classifier run dirs on feature/integrate-scvi-knn.

Precision/recall scatter: one dot per cell type (averaged across reference,
subsample_ref), colored by cell type. Rows = classifier, columns = taxonomy
level, ordered subclass -> global (finest first).

Cutoff-sensitivity ranking: same source file (label_cutoff_summary.tsv),
reused rather than re-read, comparing observed F1 at the two ends of the
tested cutoff range (0.0 and 0.75) per cell type x classifier x taxonomy
level, sorted by magnitude of drop. No "F1 < threshold" flag is applied —
that was the other arbitrary cutoff we dropped along with classify_failure_mode.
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
SENSITIVITY_CUTOFFS = (0.0, 0.75)  # endpoints of the tested cutoff sweep


def load_lcs(paths):
    return pd.read_csv(paths["lcs"], sep="\t")


def build_pr_table(lcs, organism, paths):
    lcs0 = lcs[lcs["cutoff"] == 0.0]
    sv = pd.read_csv(paths["sv"], sep="\t")
    sv = sv[sv["cutoff"] == 0.0]

    merged = lcs0.merge(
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


def build_cutoff_sensitivity_table(lcs, organism):
    sub = lcs[lcs["cutoff"].isin(SENSITIVITY_CUTOFFS)]

    # average across reference, subsample_ref -> one row per method x cell type x cutoff
    agg = (
        sub.groupby(GROUP_KEYS + ["cutoff"])
        .agg(f1_mean=("f1_score_mean", "mean"))
        .reset_index()
    )

    wide = agg.pivot_table(
        index=GROUP_KEYS, columns="cutoff", values="f1_mean"
    ).reset_index()
    lo, hi = SENSITIVITY_CUTOFFS
    if lo not in wide.columns or hi not in wide.columns:
        return pd.DataFrame()
    wide = wide.rename(columns={lo: "f1_at_0", hi: "f1_at_75"})
    wide["drop"] = wide["f1_at_0"] - wide["f1_at_75"]
    wide.insert(0, "organism", organism)

    wide["rank_within_key"] = (
        wide.groupby("key")["drop"].rank(ascending=False, method="first").astype(int)
    )
    return wide.sort_values(["key", "drop"], ascending=[True, False])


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

    pr_tables = []
    sensitivity_tables = []
    for organism, paths in ORGANISMS.items():
        lcs = load_lcs(paths)  # read once, reused for both outputs below

        pr_df = build_pr_table(lcs, organism, paths)
        pr_tables.append(pr_df)
        png = plot_organism(pr_df, organism, args.outdir)
        print(f"{organism}: wrote {png} ({len(pr_df)} rows)")

        sens_df = build_cutoff_sensitivity_table(lcs, organism)
        sensitivity_tables.append(sens_df)
        print(f"{organism}: top cutoff-sensitivity drops (subclass)")
        top = sens_df[sens_df["key"] == "subclass"].head(5)
        for _, r in top.iterrows():
            print(f"  {r['method']:<10s} {r['label']:<20s} F1(0)={r['f1_at_0']:.3f} F1(0.75)={r['f1_at_75']:.3f} drop={r['drop']:.3f}")

    combined_pr = pd.concat(pr_tables, ignore_index=True)
    pr_tsv_path = os.path.join(args.outdir, "celltype_precision_recall_summary.tsv")
    combined_pr.to_csv(pr_tsv_path, sep="\t", index=False)
    print(f"wrote {pr_tsv_path} ({len(combined_pr)} rows)")

    combined_sens = pd.concat(sensitivity_tables, ignore_index=True)
    sens_tsv_path = os.path.join(args.outdir, "celltype_cutoff_sensitivity_ranking.tsv")
    combined_sens.to_csv(sens_tsv_path, sep="\t", index=False)
    print(f"wrote {sens_tsv_path} ({len(combined_sens)} rows)")


if __name__ == "__main__":
    main()
