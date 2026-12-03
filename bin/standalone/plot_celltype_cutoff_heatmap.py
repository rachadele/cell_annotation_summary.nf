#!/usr/bin/env python
"""Per-cell-type F1 across confidence cutoffs, human and mouse (draft for manuscript Figure 3).

One heatmap block per organism, side by side and sharing the F1 colour scale:
  rows     subclass-level cell types, grouped by family (colour strip, palette order)
           and ordered within family by mean F1 at cutoff 0 over the three classifiers
  columns  classifier x confidence cutoff (8 cutoffs per classifier, equally spaced)
  fill     mean F1 over query samples, each sample first averaged over every
           reference and reference subsample size
  bottom   mean fraction of cells labelled unknown (top score <= threshold) per classifier
           x cutoff, from plot_unknown_fraction_cutoff.py (--no_unknown omits it)
  right    median author-labelled cells of the type per sample (bar, log scale) and
           the number of samples that contain the type (n)

Averaging (the rule of the current Figure 3 heatmap): subclass key, all three
classifiers, labels with support > 0 in the sample. Each sample x subclass x
classifier x cutoff F1 is the mean over every reference and reference subsample size
(human 11 references, mouse 4; sizes 50, 100 and 500 cells per type), then the cell
shows the mean over samples. NaN F1 (subclass absent from a reference) is dropped
before averaging, so a subclass is averaged only over the references that contain it.

check_layout() verifies text sizes (>= 10 pt, axis titles >= 12, panel letters >= 14),
page bounds and text overlaps on the rendered figure and refuses to save on failure.

Run from the repo root (reads ~300 MB gzipped TSV, about one minute):
  $CONDA_ENVS/scanpyenv/bin/python bin/standalone/plot_celltype_cutoff_heatmap.py \
    --hs_dir 2024-07-01/homo_sapiens_three_classifier_cmc_only/100/dataset_id/SCT/gap_false \
    --mm_dir 2024-07-01/mus_musculus_split_taxonomy/100/dataset_id/SCT/gap_false \
    --outdir combined_orgs/split_taxonomy

Outputs (outdir): <prefix>.png, <prefix>_f1.tsv, <prefix>_layout_qa.json and
manifest_<prefix>.json, prefix celltype_cutoff_heatmap.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths_config  # noqa: E402
import subprocess

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.csv as pcsv

TXT, AX, LET = 10, 12, 14
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans", "sans-serif"],
    "font.size": TXT, "axes.labelsize": AX, "xtick.labelsize": TXT, "ytick.labelsize": TXT,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "xtick.major.size": 2.5,
})
MM = 1 / 25.4
METHODS = {"scvi_rf": "scVI RF", "scvi_knn": "scVI kNN", "seurat": "Seurat"}
FAMILY_GROUP = {"Microglia": "Immune", "CNS macrophage": "Immune", "Leukocyte": "Immune"}
PALETTE_TSV = os.path.join(paths_config.get("WORKSPACE"), "benchmark-post-hoc", "manuscript_palette.tsv")
SHORT = {"Hippocampal glutamatergic": "Hippocampal glut.",
         "Cortical glutamatergic": "Cortical glut."}
COLS = ["query", "reference", "label", "f1_score", "support", "key", "cutoff", "method",
        "subsample_ref"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def family_map(path):
    m = pd.read_csv(path, sep="\t")
    fam = pd.concat([m[["subclass", "family"]].rename(columns={"subclass": "label"}),
                     m[["class", "family"]].rename(columns={"class": "label"}),
                     m[["family"]].assign(label=m["family"])])
    fam = fam.drop_duplicates("label")
    fam["family"] = fam["family"].replace(FAMILY_GROUP)
    return dict(zip(fam["label"], fam["family"]))


def load(run_dir, org, key, fmap):
    """Per sample x subclass x method x cutoff, F1 averaged over references and sizes."""
    path = os.path.join(run_dir, "aggregated_results/files/label_results.tsv.gz")
    t = pcsv.read_csv(path, parse_options=pcsv.ParseOptions(delimiter="\t"),
                      convert_options=pcsv.ConvertOptions(include_columns=COLS))
    x = t.filter(pc.and_(pc.equal(t["key"], key), pc.greater(t["support"], 0))).to_pandas()
    n_nan = {"rows": len(x), "nan_f1_dropped": int(x["f1_score"].isna().sum()),
             "references": int(x["reference"].nunique()),
             "subsample_ref": sorted(int(v) for v in x["subsample_ref"].unique())}
    x = x.dropna(subset=["f1_score"])
    x = (x.groupby(["query", "label", "method", "cutoff"])
         .agg(f1_score=("f1_score", "mean"), support=("support", "first"),
              n_ref_settings=("f1_score", "size")).reset_index())
    x["organism"] = org
    x["family"] = x["label"].map(fmap).fillna("Other")
    return x, path, n_nan


def summarise(x):
    f1 = (x.groupby(["organism", "family", "label", "method", "cutoff"])
          .agg(mean_f1=("f1_score", "mean"), sd_f1=("f1_score", "std"),
               n_samples=("query", "nunique")).reset_index())
    sup = (x[["organism", "label", "query", "support"]].drop_duplicates()
           .groupby(["organism", "label"])
           .agg(median_support=("support", "median"), n_samples_label=("query", "nunique"))
           .reset_index())
    return f1.merge(sup, on=["organism", "label"])


def row_order(d, fam_order):
    base = d[d.cutoff == 0].groupby(["family", "label"]).mean_f1.mean().reset_index()
    base["fo"] = base.family.map({f: i for i, f in enumerate(fam_order)}).fillna(len(fam_order))
    base = base.sort_values(["fo", "mean_f1"], ascending=[True, False])
    return list(base.label), list(base.family)


def check_layout(fig, letters, titles):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    fails, texts = [], []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip() or t.axes is not None and not t.axes.axison and t in t.axes.xaxis.get_ticklabels():
            continue
        floor = LET if id(t) in letters else AX if id(t) in titles else TXT
        if t.get_fontsize() < floor - 1e-6:
            fails.append(f"text {t.get_text()!r} is {t.get_fontsize()} pt (< {floor})")
        bb = t.get_window_extent(r)
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
            fails.append(f"text {t.get_text()!r} extends beyond the page")
        texts.append((t.get_text(), bb))
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][1], texts[j][1]
            ov = max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
            if ov > 0.05 * min(a.width * a.height, b.width * b.height):
                fails.append(f"text {texts[i][0]!r} overlaps {texts[j][0]!r}")
    return {"n_text": len(texts), "failures": fails}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--hs_dir", required=True)
    p.add_argument("--mm_dir", required=True)
    p.add_argument("--hs_map", default=None)
    p.add_argument("--mm_map", default="assets/census_map_mouse_author.tsv")
    p.add_argument("--key", default="subclass")
    p.add_argument("--width_mm", type=float, default=183)
    p.add_argument("--outdir", default="combined_orgs/split_taxonomy")
    p.add_argument("--prefix", default="celltype_cutoff_heatmap")
    p.add_argument("--unknown_tsv",
                   default="combined_orgs/split_taxonomy/unknown_fraction/unknown_fraction_cutoff_summary.tsv",
                   help="unknown_fraction_cutoff_summary.tsv (plot_unknown_fraction_cutoff.py): "
                        "row of the mean fraction of cells labelled unknown under each block")
    p.add_argument("--no_unknown", action="store_true", help="omit the unknown row")
    a = p.parse_args()
    if a.no_unknown:
        a.unknown_tsv = None
    os.makedirs(a.outdir, exist_ok=True)
    hs_map = a.hs_map or (sorted(glob.glob(os.path.join(a.hs_dir, "../../../../census_map_human*.tsv")))
                          or ["assets/census_map_human.tsv"])[0]

    pal = pd.read_csv(PALETTE_TSV, sep="\t", comment=None)
    fam_pal = pal[pal.level == "family"]
    fam_col = dict(zip(fam_pal.label, fam_pal.hex)) | {"Other": "#D9D9D9"}
    fam_order = list(fam_pal.label) + ["Other"]
    meth_col = dict(zip(pal[pal.level == "classifier"].label, pal[pal.level == "classifier"].hex))

    hs, hs_path, hs_nan = load(a.hs_dir, "Human", a.key, family_map(hs_map))
    mm, mm_path, mm_nan = load(a.mm_dir, "Mouse", a.key, family_map(a.mm_map))
    s = summarise(pd.concat([hs, mm]))
    s.sort_values(["organism", "family", "label", "method", "cutoff"]).to_csv(
        os.path.join(a.outdir, a.prefix + "_f1.tsv"), sep="\t", index=False, float_format="%.4g")
    cutoffs = sorted(s.cutoff.unique())
    nc = len(cutoffs)
    n_query = {"Human": hs["query"].nunique(), "Mouse": mm["query"].nunique()}

    # ---- layout in mm --------------------------------------------------------
    blocks = {}
    for org in ("Human", "Mouse"):
        d = s[s.organism == org]
        labs, fams = row_order(d, fam_order)
        blocks[org] = dict(d=d, labs=labs, fams=fams)
    probe = plt.figure()
    rr = probe.canvas.get_renderer()

    def text_mm(txt, size=TXT, weight="normal"):
        t = probe.text(0, 0, txt, fontsize=size, fontweight=weight)
        return t.get_window_extent(rr).width / probe.dpi * 25.4

    for org, b in blocks.items():
        b["disp"] = [SHORT.get(l, l) for l in b["labs"]]
        b["lab_w"] = max(text_mm(l) for l in b["disp"]) + 1.0
    n_w = text_mm("000") + 0.8
    plt.close(probe)
    ROW, STRIP, GAP, FGAP, BAR = 4.2, 2.5, 1.0, 1.0, 10.0
    BGAP = 3.0  # between the organism blocks
    fixed = sum(b["lab_w"] + STRIP + GAP + 2 * FGAP + GAP + BAR + n_w for b in blocks.values()) + BGAP + 2
    col = (a.width_mm - fixed) / (2 * 3 * nc)
    if col < 1.4:
        sys.exit(f"cells would be {col:.2f} mm wide; widen --width_mm")
    nrow = max(len(b["labs"]) for b in blocks.values())
    TOP, BOT = 19.0, 13.0
    unk = None
    if a.unknown_tsv:
        unk = pd.read_csv(a.unknown_tsv, sep="\t")
        unk = unk[unk.threshold.round(2).isin([round(c, 2) for c in cutoffs])]
    UGAP = 1.5
    EXTRA = UGAP + ROW if unk is not None else 0.0
    BOT += EXTRA
    # legends sit under the shorter (mouse) block; enlarge the page only if they do not fit
    LEG_H = 5.0 + 6 * 4.4
    nrow_m = len(blocks["Mouse"]["labs"])
    H = max(TOP + nrow * ROW + BOT, TOP + nrow_m * ROW + BOT + LEG_H + (9.0 if unk is not None else 0)) + 1.0
    W = a.width_mm
    fig = plt.figure(figsize=(W * MM, H * MM))

    def ax_at(x, y_top, w, h):  # mm from left / top
        return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])

    cmap = mpl.colormaps["viridis"]
    ucmap = mpl.colormaps["Greys"]
    norm = mpl.colors.Normalize(0, 1)
    titles, letters = set(), set()
    x0 = 1.0
    sup_lo, sup_hi = np.log10(0.6), np.log10(s.median_support.max() * 1.15)
    block_x = {}
    for k, (org, b) in enumerate(blocks.items()):
        n = len(b["labs"])
        h = n * ROW
        xs = x0 + b["lab_w"]
        block_x[org] = x0
        # family strip with row labels on its left
        ax = ax_at(xs, TOP, STRIP, h)
        for i, f in enumerate(b["fams"]):
            ax.add_patch(Rectangle((0, i), 1, 1, color=fam_col[f], lw=0))
        ax.set_xlim(0, 1); ax.set_ylim(n, 0)
        ax.set_xticks([]); ax.set_yticks(np.arange(n) + 0.5, b["disp"])
        ax.tick_params(axis="y", length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        lt = fig.text(x0 / W, 1 - 2 / H, "AB"[k], fontsize=LET, fontweight="bold", va="top", ha="left")
        letters.add(id(lt))
        tt = fig.text((xs + STRIP + GAP) / W, 1 - 2 / H, f"{org} ({n_query[org]} samples)",
                      fontsize=AX, fontweight="bold", va="top", ha="left")
        titles.add(id(tt))
        xh = xs + STRIP + GAP
        if unk is not None:
            fig.text((xs + STRIP) / W, 1 - (TOP + h + UGAP + ROW / 2) / H, "Unknown", ha="right",
                     va="center", fontsize=TXT, fontstyle="italic")
        # family separators
        bounds = [i for i in range(1, n) if b["fams"][i] != b["fams"][i - 1]]
        for j, m in enumerate(METHODS):
            axh = ax_at(xh, TOP, nc * col, h)
            dm = b["d"][b["d"].method == m].pivot(index="label", columns="cutoff", values="mean_f1")
            dm = dm.reindex(index=b["labs"], columns=cutoffs)
            axh.imshow(dm.values, cmap=cmap, norm=norm, aspect="auto", interpolation="none",
                       extent=(0, nc, n, 0))
            for bd in bounds:
                axh.axhline(bd, color="white", lw=1.2)
            axh.set_yticks([])
            axt = axh
            if unk is not None:
                axh.set_xticks([])
                axt = ax_at(xh, TOP + h + UGAP, nc * col, ROW)
                u = (unk[(unk.organism == org) & (unk.method == m)]
                     .assign(c=lambda e: e.threshold.round(2)).set_index("c")["mean"]
                     .reindex([round(c, 2) for c in cutoffs]))
                axt.imshow(u.to_numpy()[None, :], cmap=ucmap, norm=norm, aspect="auto",
                           interpolation="none", extent=(0, nc, 1, 0))
                axt.set_yticks([])
            axt.set_xticks([0.5, nc - 0.5], ["0", f"{cutoffs[-1]:g}"])
            # last label right-aligned on the block edge so it cannot run into the next block
            xl = axt.get_xticklabels()
            xl[1].set_ha("right")
            xl[1].set_transform(xl[1].get_transform() + mpl.transforms.ScaledTranslation(
                col / 2 * MM, 0, fig.dpi_scale_trans))
            axt.tick_params(axis="x", length=2, pad=1.5)
            for ax_ in {axh, axt}:
                for sp in ax_.spines.values():
                    sp.set_visible(False)
            # classifier header: coloured rule under the name
            axh.text(nc / 2, -0.9, METHODS[m].replace(" ", "\n"), ha="center", va="bottom",
                     fontsize=TXT, linespacing=1.0, transform=axh.transData, clip_on=False)
            axh.add_patch(Rectangle((0, -0.75), nc, 0.45, color=meth_col[METHODS[m]], lw=0,
                                    clip_on=False))
            xh += nc * col + (FGAP if j < 2 else 0)
        xt = fig.text((xs + STRIP + GAP + (xh - xs - STRIP - GAP) / 2) / W, 1 - (TOP + h + EXTRA + 5.5) / H,
                      "Confidence threshold", fontsize=AX, ha="center", va="top")
        titles.add(id(xt))
        # support: median cells per sample (log bar) and n samples
        xb = xh + GAP
        axb = ax_at(xb, TOP, BAR, h)
        sup = b["d"].drop_duplicates("label").set_index("label").reindex(b["labs"])
        # log10 bars drawn from 0.6 cells so a median of one cell still shows
        axb.barh(np.arange(n) + 0.5, np.log10(sup.median_support) - sup_lo, height=0.7,
                 color="#7F7F7F", left=sup_lo)
        axb.set_xlim(sup_lo, sup_hi); axb.set_ylim(n, 0)
        axb.set_xticks([0, 1], ["1", "10"]); axb.set_yticks([])
        axb.tick_params(axis="x", length=2, pad=1.5)
        for sp in ("top", "right", "left"):
            axb.spines[sp].set_visible(False)
        hb = fig.text((xb + BAR / 2) / W, 1 - (TOP - 1.0) / H, "Cells", ha="center", va="bottom",
                      fontsize=TXT, fontweight="bold")
        for i, v in enumerate(sup.n_samples_label):
            axb.text(sup_hi + 0.1 * (sup_hi - sup_lo), i + 0.5, f"{v}", va="center", ha="left",
                     fontsize=TXT, clip_on=False)
        fig.text((xb + BAR + 0.6 + n_w / 2) / W, 1 - (TOP - 1.0) / H, "n", ha="center",
                 va="bottom", fontsize=TXT, fontweight="bold")
        x0 = xb + BAR + n_w + BGAP

    # ---- legends under the mouse block ---------------------------------------
    ly = TOP + nrow_m * ROW + BOT
    lx = block_x["Mouse"] + 2
    cax = ax_at(W - 14, ly + 6.0, 3.2, LEG_H - 7.0)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="vertical",
                      ticks=[0, 0.5, 1])
    cb.ax.set_yticklabels(["0", "0.5", "1"]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, pad=1.5)
    fig.text((W - 15) / W, 1 - (ly + 1.0) / H, "Mean F1", fontsize=TXT, fontweight="bold",
             va="top", ha="left")
    used = [f for f in fam_order if f in set(s.family)]
    # one swatch per colour (Cortical glutamatergic shares Glutamatergic's colour)
    seen, entries = set(), []
    for f in used:
        if fam_col[f] not in seen:
            seen.add(fam_col[f]); entries.append(f)
    ncol = 2
    colw = (W - 18 - lx) / ncol
    if unk is not None:  # horizontal bar under the family legend
        uy = ly + LEG_H + 1.0
        fig.text(lx / W, 1 - (uy + 1.5) / H, "Fraction of cells unknown", fontsize=TXT,
                 fontweight="bold", va="center", ha="left")
        cax2 = ax_at(lx + 48, uy, 30, 3.0)
        cb2 = fig.colorbar(mpl.cm.ScalarMappable(norm, ucmap), cax=cax2, orientation="horizontal",
                           ticks=[0, 0.5, 1])
        cb2.ax.set_xticklabels(["0", "0.5", "1"]); cb2.outline.set_visible(False)
        cb2.ax.tick_params(length=2, pad=1.5)
    fig.text(lx / W, 1 - (ly + 1.0) / H, "Family", fontsize=TXT, fontweight="bold", va="top")
    for i, f in enumerate(entries):
        nper = -(-len(entries) // ncol)  # fill down each column first
        cx, cy = lx + (i // nper) * colw, ly + 5.5 + (i % nper) * 4.4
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
    fig.savefig(png, dpi=600, facecolor="white")

    inputs = [hs_path, mm_path, hs_map, a.mm_map, PALETTE_TSV] + ([a.unknown_tsv] if a.unknown_tsv else [])
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "script": "bin/standalone/plot_celltype_cutoff_heatmap.py", "git_commit": git,
        "run_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_version": "census 2024-07-01", "settings": vars(a) | {"hs_map": hs_map},
        "size_mm": [W, round(H, 1)], "cell_width_mm": round(col, 2),
        "n_query_samples": n_query, "load": {"Human": hs_nan, "Mouse": mm_nan},
        "n_celltypes": {o: len(b["labs"]) for o, b in blocks.items()},
        "inputs": {f: {"sha256": sha256(f),
                       "mtime": dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat()}
                   for f in inputs},
        "outputs": {"png": png, "png_sha256": sha256(png)},
    }
    with open(os.path.join(a.outdir, "manifest_" + a.prefix + ".json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote {png} ({W} x {H:.0f} mm, cells {col:.2f} mm); load {hs_nan} {mm_nan}")


if __name__ == "__main__":
    main()
