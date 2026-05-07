#!/usr/bin/env python3
"""
plot_config_pareto.py

F1 vs compute-cost scatter with Pareto front per taxonomy level.

Each point is one (method, reference, subsample_ref) configuration.
- x = mean macro F1 from sample_results_summary.tsv.gz (raw, no model)
- y = total compute hours from comptime_summary.tsv

Cost is method-level (cost depends only on method and subsample_ref), so
all configs with the same (method, subsample_ref) share the same y. Pareto-
optimal points (max F1, min hours) are labelled.

Usage:
    python plot_config_pareto.py \\
        --sample_results_summary aggregated_results/files/sample_results_summary.tsv.gz \\
        --comptime_summary       comptime_plots/comptime_summary.tsv \\
        --cutoff 0.0 \\
        --outdir config_pareto
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

KEY_ORDER = ["global", "family", "class", "subclass"]

# scVI processes are shared by scvi_rf and scvi_knn at the pipeline level;
# comptime tags both as "scVI RF/kNN".
COMPTIME_METHOD_ALIASES = {
    "scvi_rf":  "scVI RF/kNN",
    "scvi_knn": "scVI RF/kNN",
    "scvi":     "scVI",
    "seurat":   "Seurat",
}

METHOD_DISPLAY = {
    "scvi_rf":  "scVI RF",
    "scvi_knn": "scVI kNN",
    "scvi":     "scVI",
    "seurat":   "Seurat",
}

METHOD_COLORS = {
    "scvi_rf":  "#1f77b4",
    "scvi_knn": "#2ca02c",
    "scvi":     "#1f77b4",
    "seurat":   "#ff7f0e",
}

SUBSAMPLE_MARKERS = {50: "o", 100: "s", 500: "^"}


def shorten_ref(name):
    if pd.isna(name):
        return ""
    s = str(name)
    for needle, short in [
        ("Cortical & hippocampal", "Cortical+Hipp."),
        ("cortical  hippocampal", "Cortical+Hipp."),
        ("cortical & hippocampal", "Cortical+Hipp."),
        ("SMART-Seq v4", "SSv4"),
        ("Whole Taxonomy - ", ""),
        ("Dissection ", ""),
    ]:
        s = s.replace(needle, short)
    if len(s) > 24:
        s = s[:23] + "…"
    return s


def compute_cost_per_method_ssref(ct):
    """Total compute cost per (method, subsample_ref).

    Steps that vary by subsample_ref are summed at the requested ss_ref;
    steps tagged with a single ss_ref (subsample-independent) contribute
    to every ss_ref level once.
    """
    step_levels = (ct.groupby(["method", "step"])["subsample_ref"]
                     .nunique().reset_index()
                     .rename(columns={"subsample_ref": "n_levels"}))
    ct = ct.merge(step_levels, on=["method", "step"], how="left")

    vary  = ct[ct["n_levels"] > 1]
    const = ct[ct["n_levels"] == 1]

    cost_vary = (vary.groupby(["method", "subsample_ref"], as_index=False)
                       .agg(hrs_vary=("mean_duration", "sum"),
                            gb_vary =("mean_memory", "max")))
    cost_const = (const.groupby(["method"], as_index=False)
                         .agg(hrs_const=("mean_duration", "sum"),
                              gb_const =("mean_memory", "max")))

    ss_levels = sorted(ct["subsample_ref"].unique())
    rows = [(m, ss) for m in cost_const["method"].unique() for ss in ss_levels]
    if rows:
        const_grid = pd.DataFrame(rows, columns=["method", "subsample_ref"])
        const_grid = const_grid.merge(cost_const, on="method", how="left")
        cost = (cost_vary.merge(const_grid,
                                on=["method", "subsample_ref"], how="outer")
                          .fillna({"hrs_vary": 0, "hrs_const": 0,
                                   "gb_vary":  0, "gb_const":  0}))
    else:
        cost = cost_vary.assign(hrs_const=0, gb_const=0)

    cost["total_duration_hrs"] = cost["hrs_vary"] + cost["hrs_const"]
    cost["total_memory_gb"]    = cost[["gb_vary", "gb_const"]].max(axis=1)
    return cost[["method", "subsample_ref",
                 "total_duration_hrs", "total_memory_gb"]]


def identify_pareto(df, x_col="mean_f1", y_col="total_duration_hrs"):
    """Maximize x, minimize y. Drop rows with NaN y from the front."""
    if df.empty:
        return df.assign(pareto=False)
    df = df.copy().reset_index(drop=True)
    flags = [False] * len(df)
    order = df.sort_values(x_col, ascending=False).index.tolist()
    best_y = float("inf")
    for i in order:
        y = df.at[i, y_col]
        if pd.notna(y) and y <= best_y:
            flags[i] = True
            best_y = y
    df["pareto"] = flags
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_results_summary", required=True,
                    help="Path to sample_results_summary.tsv(.gz)")
    ap.add_argument("--comptime_summary", required=True,
                    help="Path to comptime_summary.tsv")
    ap.add_argument("--cutoff", type=float, default=0.0,
                    help="Cutoff to filter sample_results to (default 0.0)")
    ap.add_argument("--outdir", default="config_pareto",
                    help="Output directory")
    args, _ = ap.parse_known_args()

    os.makedirs(args.outdir, exist_ok=True)

    sr = pd.read_csv(args.sample_results_summary, sep="\t")
    ct = pd.read_csv(args.comptime_summary, sep="\t")

    sr = sr[sr["cutoff"] == args.cutoff].copy()
    if sr.empty:
        sys.exit(f"No rows in sample_results_summary at cutoff={args.cutoff}")

    cost = compute_cost_per_method_ssref(ct)

    f1 = (sr.groupby(["method", "reference", "subsample_ref", "key"],
                     as_index=False)
            .agg(mean_f1=("macro_f1_mean", "mean"),
                 n_queries=("count", "sum")))

    f1["ct_method"] = f1["method"].map(COMPTIME_METHOD_ALIASES).fillna(f1["method"])
    f1["subsample_ref"] = f1["subsample_ref"].astype(int)
    cost["subsample_ref"] = cost["subsample_ref"].astype(int)

    joined = f1.merge(cost,
                      left_on=["ct_method", "subsample_ref"],
                      right_on=["method", "subsample_ref"],
                      how="left", suffixes=("", "_ct"))

    # Pareto front per key
    parts = []
    for key in [k for k in KEY_ORDER if k in joined["key"].unique()]:
        sub = joined[joined["key"] == key]
        parts.append(identify_pareto(sub))
    if not parts:
        sys.exit("No taxonomy keys present in sample_results_summary")
    table = pd.concat(parts, ignore_index=True)

    # Display columns
    table["method_display"] = table["method"].map(METHOD_DISPLAY).fillna(table["method"])
    table["ref_short"] = table["reference"].apply(shorten_ref)
    table["config_label"] = (table["method_display"] + " / "
                             + table["ref_short"] + " / "
                             + table["subsample_ref"].astype(str))

    out_cols = ["key", "method", "method_display", "reference", "ref_short",
                "subsample_ref", "n_queries", "mean_f1",
                "total_duration_hrs", "total_memory_gb", "pareto"]
    table[out_cols].to_csv(os.path.join(args.outdir, "config_pareto_table.tsv"),
                           sep="\t", index=False)

    # Plot — one facet per key
    keys = [k for k in KEY_ORDER if k in table["key"].unique()]
    n = len(keys)
    fig, axes = plt.subplots(n, 1, figsize=(11, max(4.5, 3.6 * n)),
                             constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        sub = table[table["key"] == key]
        for method, mdf in sub.groupby("method"):
            color = METHOD_COLORS.get(method, "#888888")
            for ss, sdf in mdf.groupby("subsample_ref"):
                marker = SUBSAMPLE_MARKERS.get(int(ss), "o")
                ax.scatter(sdf["mean_f1"], sdf["total_duration_hrs"],
                           c=color, marker=marker, s=80, alpha=0.85,
                           edgecolors="white", linewidths=0.5,
                           label=f"{METHOD_DISPLAY.get(method, method)} / ss={ss}")

        # Pareto step line (sorted by mean_f1 ascending)
        pareto = sub[sub["pareto"]].sort_values("mean_f1")
        if not pareto.empty:
            ax.step(pareto["mean_f1"], pareto["total_duration_hrs"],
                    where="post", linestyle="--", color="grey", linewidth=0.9)
            for _, row in pareto.iterrows():
                ax.annotate(row["config_label"],
                            xy=(row["mean_f1"], row["total_duration_hrs"]),
                            xytext=(5, 5), textcoords="offset points",
                            fontsize=9, color="black",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      fc="white", ec="grey", alpha=0.85))

        ax.set_title(key.capitalize(), fontsize=16, fontweight="bold", loc="left")
        ax.set_xlabel("Mean macro F1", fontsize=14)
        ax.set_ylabel("Total compute (hours)", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True, alpha=0.3)

    # De-duplicated legend on the first axis
    handles, labels = axes[0].get_legend_handles_labels()
    seen, h_uniq, l_uniq = set(), [], []
    for h, l in zip(handles, labels):
        if l in seen:
            continue
        seen.add(l)
        h_uniq.append(h)
        l_uniq.append(l)
    fig.legend(h_uniq, l_uniq, loc="lower center",
               ncol=min(4, max(1, len(l_uniq))),
               fontsize=11, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("F1 vs Compute Cost — Pareto-optimal configurations labelled",
                 fontsize=18, fontweight="bold")

    out_png = os.path.join(args.outdir, "config_pareto.png")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}", flush=True)
    print(f"Wrote {os.path.join(args.outdir, 'config_pareto_table.tsv')}",
          flush=True)


if __name__ == "__main__":
    main()
