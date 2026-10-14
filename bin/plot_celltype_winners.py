#!/usr/bin/env python3
"""
Per cell type F1 by classifier, with the best classifier per cell type marked.

Study is the unit: F1 is averaged over references and queries within a study, then
across studies that have all methods. Intervals and the best-vs-runner-up test are
bootstrap percentile intervals over studies (paired across methods).

Output (per key):
    <key>_celltype_winners.tsv, <key>_celltype_winners.png,
    <key>_celltype_winners_wincounts.tsv, <key>_celltype_winners_caption.md
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_utils import read_tsv_chunked

USECOLS = ["study", "query", "label", "key", "method", "cutoff", "subsample_ref", "f1_score", "support"]
COLORS = {"seurat": "#1f77b4", "scvi_rf": "#d62728", "scvi_knn": "#2ca02c"}
NAMES = {"seurat": "Seurat", "scvi_rf": "scVI RF", "scvi_knn": "scVI kNN"}
OFFSETS = [-0.22, 0.0, 0.22]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label_results", required=True)
    p.add_argument("--keys", nargs="+", default=["subclass", "class"])
    p.add_argument("--cutoff", type=float, default=0.0)
    p.add_argument("--subsample_ref", default="100")
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--organism", default="")
    p.add_argument("--outdir", default="celltype_winners")
    return p.parse_args()


def summarize(d, methods, n_boot, rng):
    q = d.groupby(["label", "method", "study", "query"]).f1_score.mean().reset_index()
    st = q.groupby(["label", "method", "study"]).f1_score.mean().reset_index()
    sup = d.groupby("label").support.sum()
    rows = []
    for lab, g in st.groupby("label"):
        full = g.pivot(index="study", columns="method", values="f1_score").reindex(columns=methods).dropna()
        n = len(full)
        rec = {"label": lab, "n_studies": n, "total_support": int(sup.loc[lab]), "no_interval": n < 2}
        for m in methods:
            rec[f"f1_{m}"] = full[m].mean() if n else np.nan
        if n >= 1:
            means = full.mean().sort_values(ascending=False)
            best, run = means.index[0], means.index[1]
            rec.update(best=best, runner_up=run, diff=float((full[best] - full[run]).mean()))
        if n >= 2:  # a bootstrap over studies needs at least two studies
            idx = rng.integers(0, n, (n_boot, n))
            bd = (full[best] - full[run]).values[idx].mean(1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            rec.update(diff_lo=lo, diff_hi=hi, ci_excl0=bool(lo > 0 or hi < 0))
            for m in methods:
                rec[f"f1_{m}_lo"], rec[f"f1_{m}_hi"] = np.percentile(full[m].values[idx].mean(1), [2.5, 97.5])
        rows.append(rec)
    return pd.DataFrame(rows)


def draw(ax, R, methods, title):
    """Draw one panel of per cell type F1 on ax. R is a winners table; returns win counts."""
    R = R[R.n_studies > 0].copy()
    R["top"] = R[[f"f1_{m}" for m in methods]].max(axis=1)
    R = R.sort_values("top").reset_index(drop=True)
    wins = R.best.value_counts()
    J = R[~R.no_interval.astype(bool)]
    sig = J[J.ci_excl0.astype(bool)].best.value_counts()
    offs = np.linspace(-0.27, 0.27, len(methods))
    for i, r in R.iterrows():
        few = bool(r.no_interval)
        for off, m in zip(offs, methods):
            if not few:
                ax.plot([r[f"f1_{m}_lo"], r[f"f1_{m}_hi"]], [i + off] * 2, color=COLORS.get(m), lw=2.2, alpha=0.6)
            ax.plot(r[f"f1_{m}"], i + off, "o", color=COLORS.get(m), mfc="white" if few else COLORS.get(m), ms=11,
                    label=NAMES.get(m, m) if i == 0 else None)
        if not few and bool(r.ci_excl0):
            ax.text(1.01, i, "*", ha="left", va="center", fontsize=30, color=COLORS.get(r.best), clip_on=False)
    ax.set_yticks(range(len(R)))
    ax.set_yticklabels([f"{l} ({n})" for l, n in zip(R.label, R.n_studies)], fontsize=18)
    for t, few in zip(ax.get_yticklabels(), R.no_interval.astype(bool)):
        if few:
            t.set_color("gray")
    ax.set_ylim(-0.7, len(R) - 0.3)
    lows = R[[f"f1_{m}" for m in methods] + [f"f1_{m}_lo" for m in methods]].min().min()
    ax.set_xlim(min(0.2, lows - 0.03), 1.04)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("F1 (mean of studies, 95% interval)", fontsize=19)
    ax.tick_params(axis="x", labelsize=17)
    short = ", ".join(f"{NAMES.get(m, m).replace('scVI ', '')} {wins.get(m, 0)} ({sig.get(m, 0)})" for m in methods)
    ax.set_title(f"{title}\nwins (significant): {short}", fontsize=20)
    return wins, sig


def plot(R, methods, title, path):
    n = int((R.n_studies > 0).sum())
    fig, ax = plt.subplots(figsize=(11, max(5, 0.95 * n + 2.5)))
    wins, sig = draw(ax, R, methods, title)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.9 / fig.get_size_inches()[1]),
              ncol=len(methods), fontsize=18)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return wins, sig


def main():
    a = parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    df = read_tsv_chunked(
        a.label_results, usecols=USECOLS,
        row_filter=lambda c: (c.cutoff.astype(float) == a.cutoff) & (c.subsample_ref.astype(str) == str(a.subsample_ref)) & c.key.isin(a.keys))
    methods = [m for m in ["scvi_rf", "scvi_knn", "seurat"] if m in set(df.method)]
    if len(methods) < 2:
        sys.exit("need at least two methods in label_results")
    rng = np.random.default_rng(a.seed)
    for key in a.keys:
        d = df[df.key == key]
        if d.empty:
            print(f"no rows for key {key}, skipped")
            continue
        R = summarize(d, methods, a.n_boot, rng)
        R.round(4).to_csv(f"{a.outdir}/{key}_celltype_winners.tsv", sep="\t", index=False)
        title = f"{a.organism or 'Per cell type'} {key}: cutoff {a.cutoff:g}, ref {a.subsample_ref}".strip()
        wins, sig = plot(R, methods, title, f"{a.outdir}/{key}_celltype_winners.png")
        W = pd.DataFrame({"best": methods, "n_won": [int(wins.get(m, 0)) for m in methods],
                          "n_won_sig": [int(sig.get(m, 0)) for m in methods]})
        W["n_types"] = int((R.n_studies > 0).sum())
        W["n_types_with_interval"] = int((~R.no_interval & (R.n_studies > 0)).sum())
        W.to_csv(f"{a.outdir}/{key}_celltype_winners_wincounts.tsv", sep="\t", index=False)
        n_j = int(W.n_types.iloc[0])
        with open(f"{a.outdir}/{key}_celltype_winners_caption.md", "w") as fh:
            fh.write(
                f"**Figure. Which classifier is best for each {key}-level cell type?**\n\n"
                f"What it is: F1 per cell type for each classifier at cutoff {a.cutoff:g} and {a.subsample_ref} reference cells per type. "
                f"Each study counts once (mean over references and query samples); only studies with every classifier are used. "
                f"Types with no such study are omitted. Intervals are 2.5 to 97.5 percent bootstrap intervals over studies ({a.n_boot} resamples) "
                f"and need at least two studies; types with one study show the mean only (open symbols, gray labels), count towards wins and cannot be tested. "
                f"With two studies the interval spans only the two study values.\n\n"
                f"How to read it: rows are cell types sorted by the best classifier's F1, with the number of studies in brackets. "
                f"A star, in the winner's colour, means the best classifier beats the runner-up with a paired interval that excludes zero.\n\n"
                f"What it shows: of {n_j} cell types, "
                + ", ".join(f"{NAMES.get(m, m)} has the highest F1 in {int(wins.get(m, 0))} ({int(sig.get(m, 0))} significant)" for m in methods)
                + ".\n")
        print(key, "types:", n_j, dict(wins))


if __name__ == "__main__":
    main()
