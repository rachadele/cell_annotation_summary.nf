#!/usr/bin/env python3
"""Manuscript Figure S3: human and mouse computational cost on one figure, from the two
comptime_summary.tsv files written by bin/plot_comptime.py (no recomputation).

Rows: (A) runtime per sample (Nextflow realtime, hours) and (B) peak memory (GB); columns:
reference cells per type. Within a panel each pipeline step holds one point per method and
organism (colour = method, filled = human, open = mouse) with +-1 SD bars. Drawn at final size
(183 mm) with bin/manuscript_style.py; the rendered layout check blocks export on failure.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import manuscript_style as ms  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

STEPS = ["Ref Processing", "Query Processing", "Embedding", "Prediction"]
STEP_LABELS = {"Ref Processing": "Reference", "Query Processing": "Query", "Embedding": "Embedding", "Prediction": "Prediction"}
# scVI RF and kNN share every process, so they are one series; colours as in Figure 1
COLORS = {"scVI RF/kNN": "#0072B2", "Seurat": ms.METHOD_COLORS["seurat"]}
ORGS = {"Human": "o", "Mouse": "s"}

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--human_summary", required=True)
p.add_argument("--mouse_summary", required=True)
p.add_argument("--human_refproc", default=None, help="comptime_summary.tsv whose Ref Processing rows replace those of --human_summary")
p.add_argument("--mouse_refproc", default=None, help="comptime_summary.tsv whose Ref Processing rows replace those of --mouse_summary")
p.add_argument("--out", required=True)
a = p.parse_args()

S = {"Human": pd.read_csv(a.human_summary, sep="\t"), "Mouse": pd.read_csv(a.mouse_summary, sep="\t")}
for org, extra in (("Human", a.human_refproc), ("Mouse", a.mouse_refproc)):
    if extra:
        e = pd.read_csv(extra, sep="\t")
        S[org] = pd.concat([S[org][S[org].step != "Ref Processing"], e[e.step == "Ref Processing"]], ignore_index=True)
for d in S.values():
    d["subsample_ref"] = d["subsample_ref"].astype(int)
sizes = sorted(set().union(*(set(d.subsample_ref) for d in S.values())))

W = ms.FULL_W
left, right, top, bottom, gap, vgap, ph = 0.72, 0.08, 0.62, 1.15, 0.12, 0.62, 1.75
pw = (W - left - right - gap * (len(sizes) - 1)) / len(sizes)
H = bottom + 2 * ph + vgap + top
fig = plt.figure(figsize=(W, H))
series = [(m, o) for m in COLORS for o in ORGS]
off = dict(zip(series, np.linspace(-0.27, 0.27, len(series))))
rows = [("mean_realtime", "sd_realtime", "Runtime (h)"), ("mean_memory", "sd_memory", "Peak memory (GB)")]
axes = []
for r, (mcol, scol, ylab) in enumerate(rows):
    ymax = max(((d[mcol] + d[scol].fillna(0)).max() for d in S.values())) * 1.08
    for c, sz in enumerate(sizes):
        ax = fig.add_axes([(left + c * (pw + gap)) / W, (bottom + (1 - r) * (ph + vgap)) / H, pw / W, ph / H])
        for (meth, org), dx in off.items():
            g = S[org][(S[org].method == meth) & (S[org].subsample_ref == sz)].set_index("step")
            xs = [i + dx for i, s in enumerate(STEPS) if s in g.index]
            if not xs:
                continue
            st = [s for s in STEPS if s in g.index]
            ax.errorbar(xs, g.loc[st, mcol], yerr=g.loc[st, scol].fillna(0), fmt=ORGS[org], ms=5,
                        color=COLORS[meth], mfc=COLORS[meth] if org == "Human" else "white",
                        mew=1.2, lw=1.0, capsize=0, zorder=3)
        ax.set_xticks(range(len(STEPS)))
        ax.set_xticklabels([STEP_LABELS[s] for s in STEPS] if r == 1 else [], rotation=90, ha="right", va="center", rotation_mode="anchor")
        ax.set_xlim(-0.5, len(STEPS) - 0.5)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", lw=0.5, alpha=0.3)
        if c == 0:
            ax.set_ylabel(ylab)
        else:
            ax.tick_params(labelleft=False)
        if r == 1 and c == len(sizes) // 2:
            ax.set_xlabel("Pipeline step")
        if r == 0:
            ax.set_title(f"{sz} reference cells per type", fontsize=ms.TXT, pad=4)
        axes.append(ax)
h = [Patch(facecolor=c, label=m) for m, c in COLORS.items()]
h += [Line2D([], [], ls="", marker="o", ms=6, color="0.6", mec="0.6", label="Human (filled)"),
      Line2D([], [], ls="", marker="s", ms=6, color="0.6", mfc="white", mew=1.2, label="Mouse (open)")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.03 / H), ncol=4, borderaxespad=0,
           columnspacing=1.5, handletextpad=0.4, handlelength=1.0)
ms.letter(fig, 0.02, H - 0.42, "A")
ms.letter(fig, 0.02, bottom + ph + 0.2, "B")
qa = ms.save(fig, a.out, qa_json=os.path.splitext(a.out)[0] + "_layout_qa.json", title_axes=axes)
print(f"Saved {a.out} ({qa['n_text']} texts, layout QA passed)")

import datetime as _dt  # noqa: E402
import hashlib as _hl  # noqa: E402
import json as _json  # noqa: E402

_ins = [f for f in (a.human_summary, a.mouse_summary, a.human_refproc, a.mouse_refproc) if f]
_json.dump({"script": os.path.abspath(__file__),
            "script_sha256": _hl.sha256(open(__file__, "rb").read()).hexdigest(),
            "command": " ".join(sys.argv),
            "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "data_version": "census 2024-07-01; comptime_summary.tsv from bin/plot_comptime.py",
            "inputs": {os.path.abspath(f): {"sha256": _hl.sha256(open(f, "rb").read()).hexdigest(),
                       "mtime": _dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec="seconds")} for f in _ins},
            "outputs": {os.path.abspath(a.out): _hl.sha256(open(a.out, "rb").read()).hexdigest()}},
           open(os.path.splitext(a.out)[0] + "_manifest.json", "w"), indent=1)
