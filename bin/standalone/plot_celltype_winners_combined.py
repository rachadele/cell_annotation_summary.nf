#!/usr/bin/env python3
"""Human and mouse per cell type winners on one figure, from the two <key>_celltype_winners.tsv tables
written by bin/plot_celltype_winners.py (one per organism)."""
import argparse
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plot_celltype_winners import draw, NAMES

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--human_tsv", required=True)
p.add_argument("--mouse_tsv", required=True)
p.add_argument("--key", required=True)
p.add_argument("--out", required=True)
p.add_argument("--cutoff", default="0")
p.add_argument("--subsample_ref", default="100")
a = p.parse_args()

H, M = pd.read_csv(a.human_tsv, sep="\t"), pd.read_csv(a.mouse_tsv, sep="\t")
methods = [m for m in ["scvi_rf", "scvi_knn", "seurat"] if f"f1_{m}" in H and f"f1_{m}" in M]
nh, nm = int((H.n_studies > 0).sum()), int((M.n_studies > 0).sum())
fig, ax = plt.subplots(1, 2, figsize=(24, max(6, 1.0 * nh + 3)), gridspec_kw={"width_ratios": [1, 1]})
draw(ax[0], H, methods, "Human")
draw(ax[1], M, methods, "Mouse")
fig.suptitle(f"Per cell type F1 by classifier ({a.key} level, cutoff {a.cutoff}, ref {a.subsample_ref}); label (n studies); * = best beats runner-up",
             fontsize=18)
from matplotlib.lines import Line2D
h, l = ax[0].get_legend_handles_labels()
h.append(Line2D([], [], marker="o", color="gray", mfc="white", ls="", ms=11)); l.append("open symbol, gray label: one study (mean only, no interval)")
fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=19)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
# mouse has far fewer types: shrink its axes so row spacing matches human, top-aligned
pos = ax[1].get_position()
h = pos.height * (nm + 0.4) / (nh + 0.4)
ax[1].set_position([pos.x0, pos.y1 - h, pos.width, h])
fig.savefig(a.out, dpi=200, bbox_inches="tight")
