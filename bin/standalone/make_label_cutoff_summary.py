#!/usr/bin/env python3
"""Regenerate label_cutoff_summary.tsv from a raw label_results.tsv.gz, for
pipeline code versions that no longer write that summary file directly.

Aggregation verified against an existing (raw, summary) pair from
census-map-fixes: f1_score_mean/precision_mean/recall_mean are plain
(unweighted) means of the per-query values within each
(label, key, method, cutoff, reference, subsample_ref) bucket, *_std their
std, and n_queries is simply the row count in that bucket (not total cell
support) - confirmed by exact match against an existing summary row.
"""
import argparse
from pathlib import Path

import pandas as pd

GROUP_COLS = ["label", "key", "method", "cutoff", "reference", "subsample_ref"]
COLUMN_ORDER = [
    "label", "key", "method", "cutoff", "reference", "subsample_ref",
    "f1_score_mean", "f1_score_std", "n_queries",
    "precision_mean", "precision_std", "recall_mean", "recall_std",
]


def build_summary(label_results_path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        label_results_path, sep="\t",
        usecols=GROUP_COLS + ["f1_score", "precision", "recall"],
    )
    g = df.groupby(GROUP_COLS, as_index=False).agg(
        f1_score_mean=("f1_score", "mean"),
        f1_score_std=("f1_score", "std"),
        n_queries=("f1_score", "count"),
        precision_mean=("precision", "mean"),
        precision_std=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_std=("recall", "std"),
    )
    return g[COLUMN_ORDER]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label_results_tsv_gz", type=Path)
    ap.add_argument("out_tsv", type=Path)
    args = ap.parse_args()

    summary = build_summary(args.label_results_tsv_gz)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_tsv, sep="\t", index=False)
    print(f"Wrote {len(summary)} rows to {args.out_tsv}")
    print(summary["method"].value_counts())


if __name__ == "__main__":
    main()
