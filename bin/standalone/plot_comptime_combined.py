#!/usr/bin/env python3
"""Human and mouse computational cost on one figure, from the two comptime_summary.tsv files written by
bin/plot_comptime.py. Rows: runtime and peak memory. Columns: organism x reference size. Same bars as plot_comptime.py."""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plot_comptime import _draw_methods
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
S = {"Human": pd.read_csv(a.human_summary, sep="\t"), "Mouse": pd.read_csv(a.mouse_summary, sep="\t")}
for org, extra in (("Human", a.human_refproc), ("Mouse", a.mouse_refproc)):
    if extra:
        e = pd.read_csv(extra, sep="\t")
        S[org] = pd.concat([S[org][S[org].step != "Ref Processing"], e[e.step == "Ref Processing"]], ignore_index=True)
for d in S.values():
    d["subsample_ref"] = d["subsample_ref"].astype(str)
refs = sorted({r for d in S.values() for r in d.subsample_ref.unique()}, key=float)
metrics = [("mean_realtime", "sd_realtime", "Execution time (hours)", "A. Runtime"),
           ("mean_memory", "sd_memory", "Peak RSS (GB)", "B. Peak Resident Memory")]
ncol = len(S) * len(refs)
fig, axes = plt.subplots(2, ncol, figsize=(5.2 * ncol, 10), sharey="row", constrained_layout=True)
for r, (mean_col, sd_col, ylabel, title) in enumerate(metrics):
    top = 0.0
    k = 0
    for org, d in S.items():
        for lvl in refs:
            ax = axes[r, k]
            panel = d[d.subsample_ref == lvl]
            _draw_methods(ax, panel, mean_col, sd_col)
            if not panel.empty:
                top = max(top, (panel[mean_col].fillna(0) + panel[sd_col].fillna(0)).max())
            if r == 0:
                ax.set_title(f"{org}\nref = {lvl}", fontsize=20, fontweight="bold", pad=10)
            if k == 0:
                ax.set_ylabel(ylabel)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            k += 1
    axes[r, 0].set_ylim(0, top * 1.15)
    axes[r, 0].annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(-90, 70), textcoords="offset points",
                        fontsize=22, fontweight="bold", ha="left", va="bottom", annotation_clip=False)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=len(h), frameon=False)
if a.note:
    fig.supxlabel(a.note, fontsize=14, x=0.01, ha="left")
fig.savefig(a.out, dpi=200, facecolor="white", bbox_inches="tight")
