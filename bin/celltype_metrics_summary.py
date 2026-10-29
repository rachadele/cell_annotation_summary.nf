#!/usr/bin/env python
"""Per-cell-type precision, recall and F1 by classifier and confidence cutoff.

Reads the aggregated label results of one organism run and writes, for every
taxonomy level (key) x cell type x classifier x cutoff, the mean and SD over query
samples of precision, recall and F1, the number of samples and the median number of
author-labelled cells per sample.

Averaging is the rule of the Figure 3 heatmap (bin/standalone/plot_celltype_cutoff_heatmap.py):
rows with support > 0 in the query sample (all author-labelled cells); rows with NaN
F1 (cell type absent from the reference) dropped; each sample x cell type x classifier
x cutoff value is first the mean over every reference and reference subsample size,
then the table reports the mean and SD of those values over samples. Precision is
NaN when a classifier never predicted the type in a sample; those rows are skipped in
the precision mean only, and n_samples_precision counts the samples left.

Outputs (outdir):
  celltype_metrics_summary.tsv    one row per key x label x method x cutoff
  celltype_metrics_per_sample.tsv.gz  the per-sample means the summary is built from
  manifest_celltype_metrics.json  inputs with sha256, settings, row counts
"""
import argparse
import datetime as dt
import hashlib
import json
import os

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

COLS = ["query", "reference", "label", "f1_score", "precision", "recall", "support",
        "key", "cutoff", "method", "subsample_ref"]
METRICS = ["precision", "recall", "f1_score"]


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
    return dict(zip(fam["label"], fam["family"]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--label_results", required=True,
                   help="label_results.tsv.gz (or label_results_meta.tsv)")
    p.add_argument("--organism", required=True)
    p.add_argument("--mapping_file", default=None,
                   help="census map with subclass/class/family columns, for the family column")
    p.add_argument("--keys", nargs="+", default=["subclass", "class", "family"])
    p.add_argument("--data_version", default="")
    p.add_argument("--outdir", default="celltype_metrics")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    t = pcsv.read_csv(a.label_results, parse_options=pcsv.ParseOptions(delimiter="\t"),
                      convert_options=pcsv.ConvertOptions(include_columns=COLS))
    mask = pc.and_(pc.is_in(t["key"], value_set=pa.array(a.keys)),
                   pc.greater(t["support"], 0))
    x = t.filter(mask).to_pandas()
    load = {"rows_support_gt0": len(x),
            "nan_f1_dropped": int(x["f1_score"].isna().sum()),
            "nan_precision_rows": int(x["precision"].isna().sum()),
            "references": int(x["reference"].nunique()),
            "subsample_ref": sorted(int(v) for v in x["subsample_ref"].unique())}
    x = x.dropna(subset=["f1_score"])

    # within each query sample: mean over references and reference sizes
    ps = (x.groupby(["key", "query", "label", "method", "cutoff"])
          .agg(precision=("precision", "mean"), recall=("recall", "mean"),
               f1_score=("f1_score", "mean"), support=("support", "first"),
               n_ref_settings=("f1_score", "size")).reset_index())

    # over samples
    g = ps.groupby(["key", "label", "method", "cutoff"])
    s = g.agg(mean_precision=("precision", "mean"), sd_precision=("precision", "std"),
              mean_recall=("recall", "mean"), sd_recall=("recall", "std"),
              mean_f1=("f1_score", "mean"), sd_f1=("f1_score", "std"),
              n_samples=("query", "nunique"), n_samples_precision=("precision", "count"),
              ).reset_index()
    sup = (ps[["key", "label", "query", "support"]].drop_duplicates()
           .groupby(["key", "label"]).support.median().rename("median_support").reset_index())
    s = s.merge(sup, on=["key", "label"])
    s.insert(0, "organism", a.organism)
    if a.mapping_file:
        s.insert(3, "family", s["label"].map(family_map(a.mapping_file)).fillna("Other"))
    s = s.sort_values(["key", "label", "method", "cutoff"])

    out = os.path.join(a.outdir, "celltype_metrics_summary.tsv")
    s.to_csv(out, sep="\t", index=False, float_format="%.4g")
    ps_out = os.path.join(a.outdir, "celltype_metrics_per_sample.tsv.gz")
    ps.to_csv(ps_out, sep="\t", index=False, float_format="%.4g")

    inputs = [a.label_results] + ([a.mapping_file] if a.mapping_file else [])
    manifest = {
        "script": "bin/celltype_metrics_summary.py",
        "run_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_version": a.data_version, "settings": vars(a), "load": load,
        "n_samples": int(ps["query"].nunique()), "n_rows_summary": len(s),
        "inputs": {os.path.basename(f): {
            "path": os.path.realpath(f), "sha256": sha256(f),
            "mtime": dt.datetime.fromtimestamp(os.path.getmtime(f)).isoformat()} for f in inputs},
        "outputs": {os.path.basename(f): sha256(f) for f in (out, ps_out)},
    }
    with open(os.path.join(a.outdir, "manifest_celltype_metrics.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote {out} ({len(s)} rows); load {load}")


if __name__ == "__main__":
    main()
