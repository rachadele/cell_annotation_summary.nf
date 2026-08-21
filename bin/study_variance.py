#!/usr/bin/env python3
"""
Compute between-study variance of cell-type F1 from label_results.tsv.gz.

Memory-light: only loads the 7 columns needed, groups by (label, study)
to per-study mean F1, then aggregates std/n_studies/systematic_failure
per (label, key, method, reference, cutoff, subsample_ref).

Output:
    study_variance_summary.tsv with columns
        label, key, method, reference, cutoff, subsample_ref,
        mean_f1, std_f1, n_studies, systematic_failure
"""

import argparse
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_utils import read_tsv_chunked

USECOLS = ["study", "label", "key", "method", "reference",
           "cutoff", "subsample_ref", "f1_score"]
SYSTEMATIC_FAILURE_THRESHOLD = 0.5
MIN_STUDIES_FOR_FAILURE = 3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label_results", required=True,
                   help="Path to label_results.tsv.gz")
    p.add_argument("--outdir", default="study_variance",
                   help="Output directory")
    p.add_argument("--cutoff", type=float, default=0.0,
                   help="Confidence cutoff to compute variance at "
                        "(default 0.0). Pass 'all' to keep all cutoffs.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    def row_filter(chunk):
        return pd.to_numeric(chunk["cutoff"], errors="coerce") == args.cutoff

    df = read_tsv_chunked(args.label_results, usecols=USECOLS,
                          row_filter=row_filter)
    df["f1_score"] = pd.to_numeric(df["f1_score"], errors="coerce")
    df["cutoff"] = pd.to_numeric(df["cutoff"], errors="coerce")
    if df.empty:
        raise SystemExit(f"No rows at cutoff={args.cutoff}")
    df["study"] = df["study"].astype(str).str.split().str[0]

    group_cols = ["label", "key", "method", "reference",
                  "cutoff", "subsample_ref", "study"]
    study_means = (
        df.groupby(group_cols, observed=True)["f1_score"]
        .mean()
        .reset_index()
        .rename(columns={"f1_score": "mean_f1_study"})
        .dropna(subset=["mean_f1_study"])
    )
    del df

    agg_cols = ["label", "key", "method", "reference", "cutoff", "subsample_ref"]
    out = (
        study_means.groupby(agg_cols, observed=True)
        .agg(mean_f1=("mean_f1_study", "mean"),
             std_f1=("mean_f1_study", "std"),
             n_studies=("mean_f1_study", "count"))
        .reset_index()
    )
    out["std_f1"] = out["std_f1"].fillna(0.0)
    out["systematic_failure"] = (
        (out["mean_f1"] < SYSTEMATIC_FAILURE_THRESHOLD)
        & (out["n_studies"] >= MIN_STUDIES_FOR_FAILURE)
    )

    out_path = os.path.join(args.outdir, "study_variance_summary.tsv")
    out.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
