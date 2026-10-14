#!/usr/bin/env python3
"""
Which classifier config (method x reference x cutoff) gives the best annotation accuracy?

Same layout as aim2-reannotation/nf-pseudobulk-de/bin/rank_configs.py, with macro F1 in place of the cross-cohort
Spearman correlation. Input is one organism's aggregated_results/files/sample_results.tsv.gz.

Unit: study. For each config the macro F1 of a study is the mean over its query samples. Only studies with a result in
EVERY config are used, so no config gains from having dropped hard studies. Uncertainty: studies are resampled with
replacement (n_boot times, the same studies for every config, so comparisons are paired). Reported per config: the
bootstrap interval of the mean, the rank interval, and whether its paired difference from the best config has an
interval that includes 0 (then it cannot be told apart from the best). Panel B is the study-centred macro F1 averaged
by method, reference and cutoff level.

Outputs (--out_dir): config_ranking.tsv, config_factor_effects.tsv, fig_config_ranking.png, config_ranking_captions.md
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_utils import METHOD_COLORS

METHODS = {"scvi_rf": ("scVI + RF", METHOD_COLORS["scvi_rf"]), "scvi_knn": ("scVI + kNN", METHOD_COLORS["scvi_knn"]), "seurat": ("Seurat", METHOD_COLORS["seurat"])}
MARKERS = ["o", "s", "^", "D", "v"]


def parse_arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample_results", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--key", default="subclass")
    p.add_argument("--metric", default="macro_f1")
    p.add_argument("--subsample_ref", default="100")
    p.add_argument("--cutoffs", default="0,0.5,0.75", help="comma-separated cutoffs to include")
    p.add_argument("--unit", choices=["study", "sample"], default="study", help="resampling unit: study mean of samples, or each sample")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_arguments()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["study", "query", "reference", "reference_acronym", "method", "cutoff", "key", "subsample_ref", args.metric]
    df = pd.read_csv(args.sample_results, sep="\t", usecols=cols)
    cutoffs = [float(c) for c in args.cutoffs.split(",")]
    df = df[(df.key == args.key) & (df.subsample_ref.astype(str) == str(args.subsample_ref)) & df.cutoff.isin(cutoffs)]
    df = df.dropna(subset=[args.metric])
    df["cutoff"] = df.cutoff.map(lambda c: f"{c:g}")
    df["ref"] = df.reference_acronym.fillna(df.reference)
    df["config"] = df.method + "|" + df.ref + "|" + df.cutoff

    unit_cols = ["study"] if args.unit == "study" else ["study", "query"]
    S = df.groupby(unit_cols + ["config"])[args.metric].mean().unstack("config")
    n_studies_all = len(S)
    S = S.dropna()  # studies with a result in every config
    configs = list(S.columns)
    X = S.to_numpy()
    n_st, n_cfg = X.shape
    mean = X.mean(axis=0)
    info = {c: dict(zip(("method", "ref", "cutoff"), c.split("|"))) for c in configs}

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n_st, size=(args.n_boot, n_st))
    boot = np.stack([X[i].mean(axis=0) for i in idx])
    ranks = (-boot).argsort(axis=1).argsort(axis=1) + 1
    best = int(np.argmax(mean))
    diff = boot[:, [best]] - boot
    lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)

    out = pd.DataFrame({
        "config": configs,
        "method": [info[c]["method"] for c in configs],
        "reference": [info[c]["ref"] for c in configs],
        "cutoff": [info[c]["cutoff"] for c in configs],
        f"mean_{args.metric}": mean,
        "ci_lo": np.percentile(boot, 2.5, axis=0), "ci_hi": np.percentile(boot, 97.5, axis=0),
        "rank": (-mean).argsort().argsort() + 1,
        "rank_lo": np.percentile(ranks, 2.5, axis=0), "rank_hi": np.percentile(ranks, 97.5, axis=0),
        "p_best": np.bincount(boot.argmax(axis=1), minlength=n_cfg) / args.n_boot,
        "diff_from_best": mean[best] - mean, "diff_lo": lo, "diff_hi": hi,
        "indistinguishable_from_best": (lo <= 0) & (hi >= 0),
    }).sort_values("rank")
    out.to_csv(args.out_dir / "config_ranking.tsv", sep="\t", index=False)

    Xc = X - X.mean(axis=1, keepdims=True)
    eff_rows = []
    factors = ["method", "ref"] + (["cutoff"] if len(set(info[c]["cutoff"] for c in configs)) > 1 else [])
    for factor in factors:
        levels = pd.Series([info[c][factor] for c in configs])
        for lv in sorted(levels.unique()):
            cols_ = np.where(levels == lv)[0]
            bs = np.array([Xc[i][:, cols_].mean() for i in idx[:500]])
            eff_rows.append({"factor": "reference" if factor == "ref" else factor, "level": lv, "effect": Xc[:, cols_].mean(),
                             "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "n_configs": len(cols_)})
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(args.out_dir / "config_factor_effects.tsv", sep="\t", index=False)

    cut_levels = sorted(set(out.cutoff), key=float)
    marker = {c: MARKERS[i % len(MARKERS)] for i, c in enumerate(cut_levels)}
    plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(38, max(11, 0.38 * n_cfg + 3)), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.75})
    ax = axes[0]
    o = out.iloc[::-1].reset_index(drop=True)
    for i, r in o.iterrows():
        col = METHODS[r.method][1]
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col, lw=3, alpha=0.7)
        ax.scatter(r[f"mean_{args.metric}"], i, s=130, color=col, marker=marker[r.cutoff],
                   edgecolor="black" if r.indistinguishable_from_best else "none", linewidth=2.2, zorder=3)
    ax.set_yticks(range(len(o)))
    ax.set_yticklabels([f"{METHODS[r.method][0]}, {r.reference}, cutoff {r.cutoff}" for _, r in o.iterrows()], fontsize=15)
    ax.set_xlabel(f"Mean {args.key} {args.metric.replace('_', ' ')} across {args.unit}s\n({args.unit}s present in every config)", fontsize=22)
    ax.set_title("A. Configs ranked by annotation accuracy", loc="left", fontsize=24, fontweight="bold")
    handles = [matplotlib.lines.Line2D([], [], marker="o", linestyle="", markersize=13, color=c, label=n) for n, c in METHODS.values()]
    handles += [matplotlib.lines.Line2D([], [], marker=marker[c], linestyle="", markersize=13, color="#52514e", label=f"cutoff {c}") for c in cut_levels]
    handles.append(matplotlib.lines.Line2D([], [], marker="o", linestyle="", markersize=13, markerfacecolor="white", markeredgecolor="black",
                                           markeredgewidth=2.2, label="black ring: cannot be told apart from the best"))
    ax.legend(handles=handles, frameon=False, fontsize=17, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)

    ax = axes[1]
    e = eff.reset_index(drop=True)
    for i, r in e.iterrows():
        ax.plot([r.lo, r.hi], [i, i], color="#52514e", lw=3)
        ax.scatter(r.effect, i, s=130, color="#52514e", zorder=3)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(len(e)))
    ax.set_yticklabels([f"{r.factor}: {METHODS[r.level][0] if r.factor == 'method' else r.level}" for _, r in e.iterrows()], fontsize=15)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.set_xlabel(f"Effect on {args.metric.replace('_', ' ')}\n(relative to the average config)", fontsize=22)
    ax.set_title("B. Effect of method, reference, cutoff", loc="left", fontsize=24, fontweight="bold")
    fig.savefig(args.out_dir / "fig_config_ranking.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    top = out.iloc[0]
    n_ind = int(out.indistinguishable_from_best.sum())
    m = f"mean_{args.metric}"
    text = f"""**Figure. Which classifier config gives the best annotation accuracy?**

What it is: for every config (method x reference x cutoff, subsample_ref {args.subsample_ref}), the mean {args.key} {args.metric.replace('_', ' ')} across {n_st} studies that have a result in all {n_cfg} configs ({n_studies_all - n_st} of {n_studies_all} studies dropped for missing configs). Each study counts once (mean over its query samples). Intervals are 2.5 to 97.5 percent bootstrap intervals over studies ({args.n_boot} resamples; the same studies are used for every config so comparisons are paired). Panel B averages the study-centred score by method, reference and cutoff.

How to read it: configs are ordered best at the top; a black ring marks configs whose paired difference from the best config has an interval including zero, so they cannot be told apart from it.

What it shows: the best config is `{top.config}` (mean {top[m]:.3f}, interval {top.ci_lo:.3f} to {top.ci_hi:.3f}); {n_ind} of {n_cfg} configs (including itself) cannot be distinguished from it. The spread between best and worst is {out[m].max() - out[m].min():.3f}.
"""
    (args.out_dir / "config_ranking_captions.md").write_text(text)
    print(text)
    print(eff.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
