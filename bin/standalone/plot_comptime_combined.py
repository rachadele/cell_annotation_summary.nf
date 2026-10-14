#!/usr/bin/env python3
"""Human and mouse computational cost on one figure, from the two comptime_summary.tsv files written by
bin/plot_comptime.py. """
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plot_comptime import COMPTIME_COLORS
from plot_utils import set_pub_style

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--human_summary", required=True)
p.add_argument("--mouse_summary", required=True)
p.add_argument("--human_refproc", default=None, help="comptime_summary.tsv whose Ref Processing rows replace those of --human_summary")
p.add_argument("--mouse_refproc", default=None, help="comptime_summary.tsv whose Ref Processing rows replace those of --mouse_summary")
p.add_argument("--note", default="", help="footnote drawn under the figure")
p.add_argument("--out", required=True)
a = p.parse_args()

set_pub_style()
plt.rcParams.update({"font.size": 16})
S = {"Human": pd.read_csv(a.human_summary, sep="\t"), "Mouse": pd.read_csv(a.mouse_summary, sep="\t")}
for org, extra in (("Human", a.human_refproc), ("Mouse", a.mouse_refproc)):
    if extra:
        e = pd.read_csv(extra, sep="\t")
        S[org] = pd.concat([S[org][S[org].step != "Ref Processing"], e[e.step == "Ref Processing"]], ignore_index=True)
for d in S.values():
    d["subsample_ref"] = d["subsample_ref"].astype(str)
style = {"Human": ("o", "-"), "Mouse": ("s", "--")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
for ax, (col, agg, scale, ylabel, title) in zip(axes, [("mean_realtime", "sum", 60.0, "Total runtime (min)", "A. Runtime"),
                                                       ("mean_memory", "max", 1.0, "Peak memory (GB)", "B. Peak memory")]):
    for org, d in S.items():
        d = d.copy(); d["x"] = d.subsample_ref.astype(float)
        for method, color in COMPTIME_COLORS.items():
            g = d[d.method == method]
            need = g.step.nunique()
            tot = g.groupby("x").agg(v=(col, agg), n=("step", "nunique"))
            tot = tot[tot.n == need]                      # only ref sizes where every step was recorded
            ax.plot(tot.index, tot.v * scale, color=color, marker=style[org][0], ls=style[org][1], lw=2.5, ms=9,
                    label=f"{method}, {org}")
    ax.set_xscale("log"); ax.set_xticks([50, 100, 500]); ax.set_xticklabels(["50", "100", "500"]); ax.minorticks_off()
    ax.set_ylim(bottom=0); ax.grid(alpha=0.3)
    ax.set_xlabel("Reference size"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncol=len(h), frameon=False, fontsize=12)
if a.note:
    fig.supxlabel(a.note, fontsize=10, x=0.01, ha="left")
fig.savefig(a.out, dpi=200, facecolor="white", bbox_inches="tight")
