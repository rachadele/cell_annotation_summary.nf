#!/usr/bin/env python
"""Fraction of query cells labelled unknown against confidence threshold, per classifier,
human and mouse, subclass level (manuscript supplementary figure).

A cell is labelled unknown at threshold t when its top subclass score is <= t (the
scorer keeps a label only when prob > cutoff; lib/utils.py classify_raw). The score is
the `confidence` column of the cutoff-0 prediction files, so one file per
sample x reference x reference size x classifier gives every threshold. Thresholds run
0 to 0.75 in steps of 0.01; the eight benchmark cutoffs are marked.

Cells: every author-labelled cell in the scored query subsample (subclass not empty and
not "unknown"), as the benchmark scores them. The sample x reference pairs are the ones
in the paper's label_results.tsv.gz (subclass key), so the human outlier studies are
left out exactly as in the paper.

Averaging (as the cell-type figures): per sample, the unknown fraction is the mean over
every reference and reference size (50, 100, 500 cells per type); the figure shows the
mean over samples with a +/- 1 SD band.

Check: for a random subset of files the unknown count computed from `confidence` is
compared with predicted_subclass == "unknown" in the scorer's own files at cutoffs
0.25, 0.5 and 0.75; mismatches are recorded in the manifest.

Two steps (run from the evaluation_summary.nf repo root):
  extract  read prediction files (thread pool, ~100k small gzipped TSVs; run in tmux)
           -> <outdir>/unknown_fraction_counts.tsv.gz (one row per file, with sha256)
  plot     -> <outdir>/unknown_fraction_cutoff.png, _summary.tsv, _layout_qa.json,
              manifest_unknown_fraction_cutoff.json

  $CONDA_ENVS/scanpyenv/bin/python bin/standalone/plot_unknown_fraction_cutoff.py extract
  $CONDA_ENVS/scanpyenv/bin/python bin/standalone/plot_unknown_fraction_cutoff.py plot
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import glob
import gzip
import hashlib
import io
import json
import os
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.csv as pcsv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths_config  # noqa: E402
from plot_celltype_cutoff_heatmap import (AX, LET, METHODS, MM, PALETTE_TSV, TXT,  # noqa: E402
                                          check_layout, sha256)
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RUNS = {
    "Human": dict(
        results=paths_config.get("NF_RESULTS") + "/knn-and-ma-et-al/2024-07-01/"
                "homo_sapiens/100/dataset_id/SCT/gap_false",
        summary="2024-07-01/homo_sapiens_three_classifier_cmc_only/100/dataset_id/SCT/gap_false"),
    "Mouse": dict(
        results=paths_config.get("NF_RESULTS") + "/"
                "annotation-benchmark-mm-probs-2026-10-28/score_split_allcutoffs",
        summary="2024-07-01/mus_musculus_split_taxonomy/100/dataset_id/SCT/gap_false"),
}
GRID = [round(k / 100, 2) for k in range(0, 76)]
BENCH = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75]
CHECK = [0.25, 0.5, 0.75]
KEY = "subclass"


def norm(s):
    return s.replace(" ", "_")


def read_pred(path, cols):
    raw = open(path, "rb").read()
    t = pcsv.read_csv(io.BytesIO(gzip.decompress(raw)),
                      parse_options=pcsv.ParseOptions(delimiter="\t"),
                      convert_options=pcsv.ConvertOptions(
                          include_columns=cols,
                          column_types={c: "string" for c in cols if c != "confidence"}))
    return t.to_pandas(), hashlib.sha256(raw).hexdigest()


def count_file(rec):
    df, h = read_pred(rec["path"], [KEY, f"predicted_{KEY}", "confidence"])
    lab = df[KEY].fillna("")
    df = df[(lab != "") & (lab.str.lower() != "unknown")]
    conf = df["confidence"].to_numpy(float)
    out = dict(rec, sha256=h, n_cells=len(df),
               n_unknown_file=int((df[f"predicted_{KEY}"] == "unknown").sum()))
    for t in GRID:
        out[f"u{t:.2f}"] = int((conf <= t).sum()) if t > 0 else 0
    return out


def check_file(rec):
    """Unknown counts in the scorer's own files at CHECK cutoffs."""
    res = {}
    for c in CHECK:
        d = os.path.dirname(rec["path"]).replace("/cutoff_0/", f"/cutoff_{c:g}/")
        f = glob.glob(os.path.join(d, "*.predictions.*.tsv.gz"))
        if len(f) != 1:
            res[c] = None
            continue
        df, _ = read_pred(f[0], [KEY, f"predicted_{KEY}"])
        lab = df[KEY].fillna("")
        df = df[(lab != "") & (lab.str.lower() != "unknown")]
        res[c] = int((df[f"predicted_{KEY}"] == "unknown").sum())
    return res


def wanted_pairs(summary_dir):
    path = os.path.join(summary_dir, "aggregated_results/files/label_results.tsv.gz")
    t = pcsv.read_csv(path, parse_options=pcsv.ParseOptions(delimiter="\t"),
                      convert_options=pcsv.ConvertOptions(
                          include_columns=["query", "study", "reference", "key"]))
    t = t.filter(pc.equal(t["key"], KEY)).to_pandas()
    t = t[["query", "study", "reference"]].drop_duplicates()
    return {(r.study, norm(r.query), norm(r.reference)) for r in t.itertuples()}, path


def extract(a):
    rows, checks, meta = [], [], {}
    for org, run in RUNS.items():
        pairs, lr = wanted_pairs(run["summary"])
        studies = sorted({p[0] for p in pairs})
        recs = []
        for size_dir in sorted(glob.glob(os.path.join(run["results"], "ref_*"))):
            size = int(os.path.basename(size_dir).split("_")[1])
            for m in METHODS:
                for st in studies:
                    for f in glob.glob(os.path.join(size_dir, "cutoff_0", m, st, "*", "*",
                                                    "predicted_meta", "*.predictions.*.tsv.gz")):
                        parts = f.split(os.sep)
                        ref, sample = parts[-4], parts[-3]
                        if (st, sample, ref) in pairs:
                            recs.append(dict(organism=org, method=m, subsample_ref=size, study=st,
                                             reference=ref, query=sample, path=f))
        found = {(r["study"], r["query"], r["reference"]) for r in recs}
        print(f"{org}: {len(recs)} files, {len(found)} of {len(pairs)} sample x reference pairs",
              flush=True)
        with cf.ThreadPoolExecutor(a.threads) as ex:
            for i, r in enumerate(ex.map(count_file, recs)):
                rows.append(r)
                if i % 5000 == 0:
                    print(f"  {org} {i}/{len(recs)}", flush=True)
        random.seed(1)
        sub = random.sample(recs, min(a.n_check, len(recs)))
        with cf.ThreadPoolExecutor(a.threads) as ex:
            for r, c in zip(sub, ex.map(check_file, sub)):
                checks.append(dict(organism=org, path=r["path"], **{f"file_{k:g}": v for k, v in c.items()}))
        meta[org] = {"label_results": lr, "label_results_sha256": sha256(lr),
                     "n_pairs_label_results": len(pairs), "n_pairs_found": len(found),
                     "n_files": len(recs), "results": run["results"]}
    df = pd.DataFrame(rows)
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, "unknown_fraction_counts.tsv.gz")
    df.to_csv(out, sep="\t", index=False)
    ck = pd.DataFrame(checks).merge(df[["path"] + [f"u{c:.2f}" for c in CHECK]], on="path")
    for c in CHECK:
        ck[f"match_{c:g}"] = ck[f"file_{c:g}"] == ck[f"u{c:.2f}"]
    ck.to_csv(os.path.join(a.outdir, "unknown_fraction_check.tsv"), sep="\t", index=False)
    meta["check"] = {f"{o}_{c:g}": f"{int(g[f'match_{c:g}'].sum())}/{len(g)} files match"
                     for o, g in ck.groupby("organism") for c in CHECK}
    meta["n_unknown_at_cutoff0_in_files"] = int(df.n_unknown_file.sum())
    meta["extracted_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    with open(os.path.join(a.outdir, "unknown_fraction_extract.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta["check"], indent=1), "unknown at cutoff 0:", meta["n_unknown_at_cutoff0_in_files"])


def plot(a):
    counts = os.path.join(a.outdir, "unknown_fraction_counts.tsv.gz")
    ext = os.path.join(a.outdir, "unknown_fraction_extract.json")
    df = pd.read_csv(counts, sep="\t")
    meta = json.load(open(ext))
    df = df[df.n_cells > 0]
    ucols = [f"u{t:.2f}" for t in GRID]
    frac = df[ucols].to_numpy(float) / df[["n_cells"]].to_numpy(float)
    long = pd.DataFrame(frac, columns=GRID)
    long[["organism", "method", "query"]] = df[["organism", "method", "query"]].to_numpy()
    long = long.melt(id_vars=["organism", "method", "query"], var_name="threshold", value_name="frac")
    per_sample = long.groupby(["organism", "method", "query", "threshold"]).frac.mean().reset_index()
    s = (per_sample.groupby(["organism", "method", "threshold"]).frac
         .agg(mean="mean", sd="std", median="median", n_samples="size").reset_index())
    pooled = df.groupby(["organism", "method"])[ucols + ["n_cells"]].sum()
    pooled = (pooled[ucols].div(pooled.n_cells, axis=0).rename(columns=dict(zip(ucols, GRID)))
              .reset_index().melt(id_vars=["organism", "method"], var_name="threshold",
                                  value_name="pooled_cells"))
    s = s.merge(pooled, on=["organism", "method", "threshold"])
    s["method_label"] = s.method.map(METHODS)
    s.to_csv(os.path.join(a.outdir, a.prefix + "_summary.tsv"), sep="\t", index=False,
             float_format="%.4g")

    pal = pd.read_csv(PALETTE_TSV, sep="\t")
    col = dict(zip(pal[pal.level == "classifier"].label, pal[pal.level == "classifier"].hex))
    W, H = a.width_mm, a.height_mm
    fig, axes = plt.subplots(1, 2, figsize=(W * MM, H * MM), sharey=True)
    letters, titles = set(), set()
    for k, (ax, org) in enumerate(zip(axes, ("Human", "Mouse"))):
        d = s[s.organism == org]
        for m, lab in METHODS.items():
            e = d[d.method == m].sort_values("threshold")
            x = e.threshold.to_numpy(float)
            ax.fill_between(x, (e["mean"] - e.sd).clip(0), (e["mean"] + e.sd).clip(upper=1),
                            color=col[lab], alpha=0.18, lw=0)
            ax.plot(x, e["mean"], color=col[lab], lw=1.8, label=lab)
            b = e[e.threshold.isin(BENCH)]
            ax.plot(b.threshold, b["mean"], "o", ms=3.5, color=col[lab])
        n = d.n_samples.max()
        tt = ax.set_title(f"{org} ({n} samples)", fontsize=AX, fontweight="bold", loc="left")
        titles.add(id(tt))
        xl = ax.set_xlabel("Confidence threshold")
        titles.add(id(xl))
        ax.set_xlim(0, 0.75); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "0.25", "0.5", "0.75"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        lt = fig.text(0.005 + k * 0.5, 0.985, "AB"[k], fontsize=LET, fontweight="bold",
                      va="top", ha="left")
        letters.add(id(lt))
    yl = axes[0].set_ylabel("Fraction labelled unknown")
    titles.add(id(yl))
    axes[0].legend(frameon=False, loc="upper left", fontsize=TXT, handlelength=1.5)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.2, top=0.86, wspace=0.12)

    qa = check_layout(fig, letters, titles)
    with open(os.path.join(a.outdir, a.prefix + "_layout_qa.json"), "w") as fh:
        json.dump(qa, fh, indent=2)
    if qa["failures"]:
        fig.savefig(os.path.join(a.outdir, a.prefix + "_FAILED_QA.png"), dpi=200, facecolor="white")
        sys.exit("layout QA failed:\n  " + "\n  ".join(qa["failures"]))
    png = os.path.join(a.outdir, a.prefix + ".png")
    fig.savefig(png, dpi=600, facecolor="white")

    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    inputs = [counts, ext, PALETTE_TSV] + [meta[o]["label_results"] for o in RUNS]
    manifest = {
        "script": "bin/standalone/plot_unknown_fraction_cutoff.py", "git_commit": git,
        "run_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_version": "census 2024-07-01; human knn-and-ma-et-al; mouse "
                        "annotation-benchmark-mm-probs-2026-10-28 score_split_allcutoffs",
        "settings": vars(a), "key": KEY, "rule": "unknown if top score <= threshold",
        "averaging": "per sample mean over references and reference sizes, then mean and SD over samples",
        "extract": meta,
        "prediction_files_sha256": "per file in unknown_fraction_counts.tsv.gz (column sha256)",
        "inputs": {f: {"sha256": sha256(f),
                       "mtime": dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat()}
                   for f in inputs},
        "at_benchmark_cutoffs": s[s.threshold.isin(CHECK)][
            ["organism", "method", "threshold", "mean", "sd", "pooled_cells"]].round(3).to_dict("records"),
        "outputs": {"png": png, "png_sha256": sha256(png)},
    }
    with open(os.path.join(a.outdir, "manifest_" + a.prefix + ".json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(s[s.threshold.isin(CHECK)][["organism", "method", "threshold", "mean", "sd", "pooled_cells"]]
          .to_string(index=False))
    print(f"wrote {png}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["extract", "plot"])
    p.add_argument("--outdir", default="combined_orgs/split_taxonomy/unknown_fraction")
    p.add_argument("--prefix", default="unknown_fraction_cutoff")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--n_check", type=int, default=300)
    p.add_argument("--width_mm", type=float, default=170)
    p.add_argument("--height_mm", type=float, default=75)
    a = p.parse_args()
    extract(a) if a.step == "extract" else plot(a)


if __name__ == "__main__":
    main()
