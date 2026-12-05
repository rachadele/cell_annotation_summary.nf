#!/usr/bin/env python3
"""Per-study F1 by cell type at the production configuration, human and mouse (supplementary figure).

Answers: how much does F1 for each cell type vary between studies of origin?

One block per organism, side by side and sharing the F1 axis:
  rows    subclass-level cell types, grouped by family (colour strip) in the order of
          Figure 3 (plot_celltype_cutoff_heatmap.py: family palette order, then mean F1
          at cutoff 0 over the three classifiers, read from its <prefix>_f1.tsv)
  points  one per study: mean F1 over that study's query samples, coloured by study
          (level "study" of manuscript_palette.tsv, assigned in alphabetical study order
          within each organism; same marker for all studies, small vertical and horizontal jitter)
  box     spread of the study means (median, quartiles, whiskers to 1.5 IQR)
  right   number of studies that contain the cell type (n)
  top row "All cell types (macro F1)": each study's subclass macro F1 (mean over its query
          samples, from sample_results.tsv.gz) with the same colours and box

Configuration (final production setting): scVI random forest, aggregated reference
("whole cortex" in the results files), 500 reference cells per type, confidence threshold 0,
subclass key, labels with support > 0. Per-study means equal those in
study_variance/study_variance_summary.tsv for that setting. The manifest records the macro F1
mean and SD across query samples at this configuration (final_config_macro_f1).

Run from the repo root:
  /home/rschwartz/anaconda3/envs/scanpyenv/bin/python bin/standalone/plot_study_variance_combined.py \
    --hs_dir 2024-07-01/homo_sapiens_three_classifier_cmc_only/100/dataset_id/SCT/gap_false \
    --mm_dir 2024-07-01/mus_musculus_split_taxonomy/100/dataset_id/SCT/gap_false \
    --outdir combined_orgs/split_taxonomy

Outputs (outdir): <prefix>.png, <prefix>_points.tsv, <prefix>_macro_points.tsv, <prefix>_layout_qa.json,
manifest_<prefix>.json; prefix study_variance_production. The manifest records the minimum
pairwise CIEDE2000 colour difference among each organism's study colours under normal vision
and simulated protanopia, deuteranopia and tritanopia (Machado et al. 2009, severity 1).
"""
import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_celltype_cutoff_heatmap import (  # noqa: E402  (also sets the shared rcParams)
    AX, LET, MM, PALETTE_TSV, SHORT, TXT, check_layout, family_map, row_order, sha256)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.csv as pcsv  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ALL_ROW, ALL_LABEL = "__all__", "All cell types (macro F1)"
COLS = ["query", "study", "reference", "label", "f1_score", "support", "key", "cutoff",
        "method", "subsample_ref"]
# Machado et al. (2009) colour-vision-deficiency matrices, severity 1, linear RGB.
CVD = {"normal": np.eye(3),
       "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                           [-0.003882, -0.048116, 1.051998]]),
       "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                           [-0.011820, 0.042940, 0.968881]]),
       "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                           [0.004733, 0.691367, 0.303900]])}


def cvd_min_delta_e(hexes):
    """Minimum pairwise CIEDE2000 difference among hexes, per vision type."""
    from itertools import combinations
    from skimage.color import deltaE_ciede2000, rgb2lab
    rgb = np.array([mpl.colors.to_rgb(h) for h in hexes])
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    out = {}
    for k, m in CVD.items():
        c = np.clip(lin @ m.T, 0, 1)
        lab = rgb2lab(np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)[None])[0]
        out[k] = round(float(min(deltaE_ciede2000(lab[i], lab[j])
                                 for i, j in combinations(range(len(hexes)), 2))), 1)
    return out


def load(run_dir, org, a, fmap):
    path = os.path.join(run_dir, "aggregated_results/files/label_results.tsv.gz")
    t = pcsv.read_csv(path, parse_options=pcsv.ParseOptions(delimiter="\t"),
                      convert_options=pcsv.ConvertOptions(include_columns=COLS))
    t = t.filter(pc.and_(pc.equal(t["key"], a.key), pc.equal(t["reference"], a.reference)))
    x = t.to_pandas()
    x = x[(x.method == a.method) & (x.cutoff == a.cutoff) & (x.subsample_ref == a.subsample_ref)
          & (x.support > 0)].dropna(subset=["f1_score"])
    x["study"] = x["study"].str.split().str[0]
    n_query = x["query"].nunique()
    pts = (x.groupby(["label", "study"])
           .agg(mean_f1=("f1_score", "mean"), n_query=("query", "nunique")).reset_index())
    pts["organism"] = org
    pts["family"] = pts["label"].map(fmap).fillna("Other")
    spath = os.path.join(run_dir, "aggregated_results/files/sample_results.tsv.gz")
    s = pd.read_csv(spath, sep="\t", usecols=["query", "study", "reference", "macro_f1", "key",
                                              "cutoff", "method", "subsample_ref"])
    s = s[(s.key == a.key) & (s.reference == a.reference) & (s.method == a.method)
          & (s.cutoff == a.cutoff) & (s.subsample_ref == a.subsample_ref)].dropna(subset=["macro_f1"])
    s["study"] = s["study"].str.split().str[0]
    macro = (s.groupby("study").agg(mean_f1=("macro_f1", "mean"), n_query=("query", "nunique"))
             .reset_index().assign(organism=org))
    overall = {"mean": round(float(s.macro_f1.mean()), 4), "sd": round(float(s.macro_f1.std()), 4),
               "n_query": int(s["query"].nunique()), "n_studies": int(s.study.nunique())}
    return pts, path, n_query, macro, overall, spath


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--hs_dir", required=True)
    p.add_argument("--mm_dir", required=True)
    p.add_argument("--hs_map", default=None)
    p.add_argument("--mm_map", default="assets/census_map_mouse_author.tsv")
    p.add_argument("--order_tsv", default="combined_orgs/split_taxonomy/celltype_cutoff_heatmap_f1.tsv",
                   help="Figure 3 summary used for the row order")
    p.add_argument("--key", default="subclass")
    p.add_argument("--method", default="scvi_rf")
    p.add_argument("--reference", default="whole cortex")
    p.add_argument("--subsample_ref", type=int, default=500)
    p.add_argument("--cutoff", type=float, default=0.0)
    p.add_argument("--width_mm", type=float, default=180)
    p.add_argument("--outdir", default="combined_orgs/split_taxonomy")
    p.add_argument("--prefix", default="study_variance_production")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    hs_map = a.hs_map or (sorted(glob.glob(os.path.join(a.hs_dir, "../../../../census_map_human*.tsv")))
                          or ["assets/census_map_human.tsv"])[0]

    pal = pd.read_csv(PALETTE_TSV, sep="\t", comment=None)
    fam_pal = pal[pal.level == "family"]
    fam_col = dict(zip(fam_pal.label, fam_pal.hex)) | {"Other": "#D9D9D9"}
    fam_order = list(fam_pal.label) + ["Other"]
    st_pal = pal[pal.level == "study"]
    study_colors = list(st_pal.sort_values("label", key=lambda v: v.astype(int)).hex)

    hs, hs_path, nq_hs, hs_mac, hs_all, hs_spath = load(a.hs_dir, "Human", a, family_map(hs_map))
    mm, mm_path, nq_mm, mm_mac, mm_all, mm_spath = load(a.mm_dir, "Mouse", a, family_map(a.mm_map))
    macro = {"Human": hs_mac, "Mouse": mm_mac}
    overall = {"Human": hs_all, "Mouse": mm_all}
    pts = pd.concat([hs, mm])
    order = pd.read_csv(a.order_tsv, sep="\t")

    blocks = {}
    for org, n_q in (("Human", nq_hs), ("Mouse", nq_mm)):
        d = pts[pts.organism == org]
        labs, fams = row_order(order[order.organism == org], fam_order)
        keep = [(l, f) for l, f in zip(labs, fams) if l in set(d.label)]
        missing = set(d.label) - set(labs)
        if missing:
            sys.exit(f"{org}: labels missing from {a.order_tsv}: {sorted(missing)}")
        studies = sorted(set(d.study) | set(macro[org].study))
        if len(studies) > len(study_colors):
            sys.exit(f"{org}: {len(studies)} studies, only {len(study_colors)} study colours")
        style = {s: study_colors[i] for i, s in enumerate(studies)}
        # summary row first: each study's macro F1 at this configuration
        mac = macro[org].assign(label=ALL_ROW)
        blocks[org] = dict(d=pd.concat([mac, d]), labs=[ALL_ROW] + [k[0] for k in keep],
                           fams=[None] + [k[1] for k in keep],
                           studies=studies, style=style, n_query=n_q)
    pts.sort_values(["organism", "family", "label", "study"]).to_csv(
        os.path.join(a.outdir, a.prefix + "_points.tsv"), sep="\t", index=False, float_format="%.4g")
    pd.concat(macro.values()).to_csv(os.path.join(a.outdir, a.prefix + "_macro_points.tsv"),
                                     sep="\t", index=False, float_format="%.4g")

    # ---- layout in mm --------------------------------------------------------
    probe = plt.figure()
    rr = probe.canvas.get_renderer()

    def text_mm(txt, size=TXT):
        return probe.text(0, 0, txt, fontsize=size).get_window_extent(rr).width / probe.dpi * 25.4

    for b in blocks.values():
        b["disp"] = [ALL_LABEL if l == ALL_ROW else SHORT.get(l, l) for l in b["labs"]]
        b["lab_w"] = max(text_mm(l) for l in b["disp"]) + 1.0
    n_w = text_mm("00") + 1.5
    plt.close(probe)
    ROW, STRIP, GAP, BGAP = 4.6, 2.5, 1.0, 4.0
    TOP, BOT = 12.0, 12.0
    plot_w = (a.width_mm - 2 - BGAP - sum(b["lab_w"] + STRIP + GAP + n_w for b in blocks.values())) / 2
    LROW = 4.4
    nrow_h = len(blocks["Human"]["labs"])
    nrow_m = len(blocks["Mouse"]["labs"])
    used_fams = [f for f in fam_order if f in set(pts.family)]
    seen, fam_entries = set(), []
    for f in used_fams:  # one swatch per colour, as Figure 3
        if fam_col[f] not in seen:
            seen.add(fam_col[f]); fam_entries.append(f)
    # legends below the mouse block: study legends (human, mouse) then families
    n_leg_rows = max(len(blocks["Human"]["studies"]), len(blocks["Mouse"]["studies"])) + 1
    n_fam_rows = -(-len(fam_entries) // 2) + 2
    leg_h = (n_leg_rows + n_fam_rows) * LROW + 4
    H = max(TOP + nrow_h * ROW + BOT, TOP + nrow_m * ROW + BOT + leg_h) + 1
    W = a.width_mm
    fig = plt.figure(figsize=(W * MM, H * MM))

    def ax_at(x, y_top, w, h):
        return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])

    titles, letters = set(), set()
    x0 = 1.0
    block_x = {}
    rng = np.random.default_rng(0)
    for k, (org, b) in enumerate(blocks.items()):
        n = len(b["labs"])
        h = n * ROW
        xs = x0 + b["lab_w"]
        ax = ax_at(xs, TOP, STRIP, h)
        for i, f in enumerate(b["fams"]):
            if f is None:
                continue
            ax.add_patch(Rectangle((0, i), 1, 1, color=fam_col[f], lw=0))
        ax.set_xlim(0, 1); ax.set_ylim(n, 0)
        ax.set_xticks([]); ax.set_yticks(np.arange(n) + 0.5, b["disp"])
        ax.tick_params(axis="y", length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        xp = xs + STRIP + GAP
        block_x[org] = x0
        lt = fig.text(x0 / W, 1 - 1.5 / H, "AB"[k], fontsize=LET, fontweight="bold", va="top")
        letters.add(id(lt))
        tt = fig.text(xp / W, 1 - 1.5 / H,
                      f"{org}, {len(b['studies'])} studies",
                      fontsize=AX, fontweight="bold", va="top")
        titles.add(id(tt))
        axp = ax_at(xp, TOP, plot_w, h)
        bounds = [i for i in range(1, n) if b["fams"][i] != b["fams"][i - 1]]
        for bd in bounds:
            axp.axhline(bd, color="#555555" if bd == 1 else "#BBBBBB", lw=0.9 if bd == 1 else 0.6)
        for xv in (0.25, 0.5, 0.75):
            axp.axvline(xv, color="#E5E5E5", lw=0.5, zorder=0)
        vals = [b["d"].loc[b["d"].label == l, "mean_f1"].values for l in b["labs"]]
        axp.boxplot(vals, positions=np.arange(n) + 0.5, vert=False, widths=0.6, whis=1.5,
                    showfliers=False, manage_ticks=False,
                    boxprops=dict(color="#555555", lw=0.8), whiskerprops=dict(color="#555555", lw=0.8),
                    capprops=dict(color="#555555", lw=0.8), medianprops=dict(color="#222222", lw=1.4))
        for s in b["studies"]:
            ds = b["d"][b["d"].study == s]
            yy = np.array([b["labs"].index(l) for l in ds.label]) + 0.5 + rng.uniform(-0.25, 0.25, len(ds))
            xx = ds.mean_f1 + rng.uniform(-0.012, 0.012, len(ds))
            axp.scatter(xx, yy, s=14, marker="o", color=b["style"][s], edgecolor="#222222",
                        lw=0.4, alpha=0.95, zorder=3)
        axp.set_xlim(-0.03, 1.03); axp.set_ylim(n, 0)
        axp.set_yticks([]); axp.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        axp.tick_params(axis="x", length=2, pad=1.5)
        for sp in ("top", "right", "left"):
            axp.spines[sp].set_visible(False)
        xt = fig.text((xp + plot_w / 2) / W, 1 - (TOP + h + 5.0) / H, "Mean F1 per study",
                      fontsize=AX, ha="center", va="top")
        titles.add(id(xt))
        nc = b["d"].groupby("label").study.nunique().reindex(b["labs"])
        for i, v in enumerate(nc):
            fig.text((xp + plot_w + 1.0) / W, 1 - (TOP + (i + 0.5) * ROW) / H, f"{v}",
                     fontsize=TXT, va="center", ha="left")
        fig.text((xp + plot_w + 1.0) / W, 1 - (TOP - 0.8) / H, "n", fontsize=TXT,
                 fontweight="bold", va="bottom", ha="left")
        x0 = xp + plot_w + n_w + BGAP

    # ---- legends under the mouse block ---------------------------------------
    ly = TOP + nrow_m * ROW + BOT
    lx = block_x["Mouse"] + 1
    colw = (W - lx) / 2
    for j, org in enumerate(("Human", "Mouse")):
        b = blocks[org]
        cx = lx + j * colw
        fig.text(cx / W, 1 - ly / H, f"{org} study", fontsize=TXT, fontweight="bold", va="top")
        for i, s in enumerate(b["studies"]):
            cy = ly + (i + 1) * LROW + 2
            fig.add_artist(Line2D([(cx + 1.5) / W], [1 - cy / H], marker="o", color=b["style"][s],
                                  ms=6, mec="#222222", mew=0.4, ls="none", transform=fig.transFigure))
            fig.text((cx + 3.5) / W, 1 - cy / H, s, fontsize=TXT, va="center")
    fy = ly + n_leg_rows * LROW + 3
    fig.text(lx / W, 1 - fy / H, "Family", fontsize=TXT, fontweight="bold", va="top")
    nper = -(-len(fam_entries) // 2)
    for i, f in enumerate(fam_entries):
        cx, cy = lx + (i // nper) * colw, fy + 4.5 + (i % nper) * LROW
        fig.patches.append(Rectangle((cx / W, 1 - (cy + 3) / H), 2.6 / W, 3 / H, color=fam_col[f],
                                     transform=fig.transFigure, figure=fig))
        fig.text((cx + 3.6) / W, 1 - (cy + 1.5) / H, SHORT.get(f, f), fontsize=TXT, va="center")

    qa = check_layout(fig, letters, titles)
    with open(os.path.join(a.outdir, a.prefix + "_layout_qa.json"), "w") as fh:
        json.dump(qa, fh, indent=2)
    png = os.path.join(a.outdir, a.prefix + ".png")
    if qa["failures"]:
        fig.savefig(os.path.join(a.outdir, a.prefix + "_FAILED_QA.png"), dpi=200, facecolor="white")
        sys.exit("layout QA failed:\n  " + "\n  ".join(qa["failures"]))
    fig.savefig(png, dpi=300, facecolor="white")

    inputs = [hs_path, mm_path, hs_spath, mm_spath, hs_map, a.mm_map, a.order_tsv, PALETTE_TSV]
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sd = pts.groupby(["organism", "label"]).mean_f1.agg(["std", "count"]).reset_index()
    manifest = {
        "script": "bin/standalone/plot_study_variance_combined.py", "git_commit": git,
        "run_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_version": "census 2024-07-01", "settings": vars(a) | {"hs_map": hs_map},
        "size_mm": [W, round(H, 1)],
        "n_query_samples": {o: b["n_query"] for o, b in blocks.items()},
        "final_config_macro_f1": overall,
        "n_studies": {o: len(b["studies"]) for o, b in blocks.items()},
        "n_celltypes": {o: len(b["labs"]) for o, b in blocks.items()},
        "study_colors": {o: b["style"] for o, b in blocks.items()},
        "study_color_min_ciede2000": {o: cvd_min_delta_e(list(b["style"].values()))
                                      for o, b in blocks.items()},
        "median_between_study_sd_f1": {o: round(float(g["std"].median()), 4)
                                       for o, g in sd[sd["count"] >= 2].groupby("organism")},
        "inputs": {f: {"sha256": sha256(f),
                       "mtime": dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat()}
                   for f in inputs},
        "outputs": {"png": png, "png_sha256": sha256(png)},
    }
    with open(os.path.join(a.outdir, "manifest_" + a.prefix + ".json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote {png} ({W} x {H:.0f} mm)")


if __name__ == "__main__":
    main()
