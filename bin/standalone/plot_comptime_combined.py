#!/usr/bin/env python3
"""Manuscript Figure S3: human and mouse computational cost on one figure, from the two
comptime_summary.tsv files written by bin/plot_comptime.py (no recomputation).

(A) Runtime per sample (Nextflow realtime, hours), stacked over the per-sample steps (query
processing, scVI embedding, prediction), and (B) peak memory per sample (GB, maximum over those
steps), by reference cells per type; colour = method, hatched = mouse. Seurat's once-per-reference
processing is stated in panel A from the same tables. Drawn at final size (183 mm) with
bin/manuscript_style.py; the rendered layout check blocks export on failure. Also writes
<out>_per_sample.tsv with the plotted totals.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import manuscript_style as ms  # noqa: E402
import matplotlib as mpl  # noqa: E402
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

# ---- per-sample cost: runtime summed over the per-sample steps, peak memory = max over them ----
SAMPLE_STEPS = ["Query Processing", "Embedding", "Prediction"]
SHADE = {"Query Processing": 1.0, "Embedding": 0.62, "Prediction": 0.35}   # fraction of method colour
STEP_NAMES = {"Query Processing": "Query processing", "Embedding": "scVI embedding", "Prediction": "Prediction"}
series = [(m, o) for o in ORGS for m in COLORS]          # Human scVI, Human Seurat, Mouse scVI, Mouse Seurat


def tint(c, f):
    r = np.array(mpl.colors.to_rgb(c))
    return tuple(1 - f * (1 - r))   # f = 1: the colour itself; smaller f: lighter


W = ms.FULL_W
H = 92 * ms.MM
fig = plt.figure(figsize=(W, H))
axA = fig.add_axes([0.8 / W, 0.62 / H, 2.9 / W, 2.45 / H])
axB = fig.add_axes([4.45 / W, 0.62 / H, 2.65 / W, 2.45 / H])
bw, gap_g = 0.18, 0.25
xs, xl = {}, []
for gi, sz in enumerate(sizes):
    for k, (m, o) in enumerate(series):
        xs[(sz, m, o)] = gi * (len(series) * bw + gap_g) + k * bw
    xl.append(np.mean([xs[(sz, m, o)] for m, o in series]))
mem_rows = []
for (sz, m, o), x in xs.items():
    g = S[o][(S[o].method == m) & (S[o].subsample_ref == sz) & S[o].step.isin(SAMPLE_STEPS)].set_index("step")
    base = 0.0
    for st in SAMPLE_STEPS:
        if st not in g.index:
            continue
        v = float(g.loc[st, "mean_realtime"])
        axA.bar(x, v, bw * 0.92, bottom=base, color=tint(COLORS[m], SHADE[st]),
                hatch="////" if o == "Mouse" else None, edgecolor="white" if o == "Human" else COLORS[m],
                linewidth=0.0 if o == "Human" else 0.4)
        base += v
    pk = g["mean_memory"].astype(float)
    axB.bar(x, pk.max(), bw * 0.92, color=tint(COLORS[m], 1.0) if o == "Human" else "white",
            hatch="////" if o == "Mouse" else None, edgecolor=COLORS[m], linewidth=0.8)
    mem_rows.append(dict(subsample_ref=sz, method=m, organism=o, runtime_h=base, peak_gb=pk.max(),
                         peak_step=pk.idxmax()))
for ax, yl in ((axA, "Runtime per sample (h)"), (axB, "Peak memory (GB)")):
    ax.set_xticks(xl)
    ax.set_xticklabels([str(z) for z in sizes])
    ax.set_xlabel("Reference cells per type")
    ax.set_ylabel(yl)
    ax.set_xlim(-0.25, xs[(sizes[-1],) + series[-1]] + 0.25)
    ax.grid(axis="y", lw=0.5, alpha=0.3)
    ax.set_axisbelow(True)
axB.set_ylim(0, max(r["peak_gb"] for r in mem_rows) * 1.7)  # headroom for the note
# per-reference cost (Seurat only; scVI uses Census embeddings): stated from the data, not drawn
ref = [(o, S[o][S[o].step == "Ref Processing"]) for o in ORGS]
ref_txt = [f"{o.lower()}, {int(r.subsample_ref.iloc[0])} cells per type):\n"
           f"{r.mean_realtime.iloc[0]:.3f} h, {r.mean_memory.iloc[0]:.1f} GB" for o, r in ref if len(r)]
if ref_txt:
    axB.text(0.03, 0.98, "Seurat reference processing,\nonce per reference\n(" + "\n".join(ref_txt),
             transform=axB.transAxes, va="top", ha="left", fontsize=ms.TXT, linespacing=1.15)
h = [Patch(facecolor=c, label=m) for m, c in COLORS.items()]
h += [Patch(facecolor="0.55", edgecolor="0.55", label="Human"),
      Patch(facecolor="white", edgecolor="0.3", hatch="////", label="Mouse")]
h += [Patch(facecolor=tint(COLORS["scVI RF/kNN"], SHADE[st]), label=STEP_NAMES[st]) for st in SAMPLE_STEPS]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.1 / W, 1 - 0.03 / H), ncol=4, borderaxespad=0,
           columnspacing=1.0, handletextpad=0.4, handlelength=1.4)
ms.letter(fig, 0.02, 3.2 + 0.05, "A")
ms.letter(fig, 3.85, 3.2 + 0.05, "B")
qa = ms.save(fig, a.out, qa_json=os.path.splitext(a.out)[0] + "_layout_qa.json", title_axes=[axA, axB])
pd.DataFrame(mem_rows).to_csv(os.path.splitext(a.out)[0] + "_per_sample.tsv", sep="\t", index=False)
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
