#!/usr/bin/env python3
"""Join study and reference metadata to aggregated results."""

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_results", default="sample_results.tsv")
    parser.add_argument("--label_results", default="label_results.tsv")
    parser.add_argument("--study_meta", default="study_metadata_mus_musculus.tsv")
    parser.add_argument("--ref_meta", default="reference_metadata_mus_musculus.tsv")
    parser.add_argument("--outdir", default=".")
    args, _ = parser.parse_known_args()

    # Pre-cast common columns at read time so the full label_results frame
    # does not have to materialize as object/float64. Missing keys in this
    # dict are silently ignored by pandas, so it is safe to over-list.
    NUMERIC_DTYPES = {
        c: "float32" for c in [
            "f1_score", "precision", "recall", "accuracy",
            "weighted_f1", "weighted_precision", "weighted_recall",
            "macro_f1", "macro_precision", "macro_recall",
            "micro_f1", "micro_precision", "micro_recall",
            "nmi", "ari", "overall_accuracy",
            "cutoff",
        ]
    }
    CATEGORICAL_DTYPES = {
        c: "category" for c in [
            "method", "key", "label", "subsample_ref",
            "reference_acronym", "ref_split", "region_match", "organism",
            "treatment_state", "genotype", "strain", "age",
            "sex",
        ]
    }
    READ_DTYPES = {**NUMERIC_DTYPES, **CATEGORICAL_DTYPES}

    study_meta = pd.read_csv(args.study_meta, sep="\t")
    study_meta = study_meta[["study", "suspension_type"]].rename(
        columns={"suspension_type": "query_suspension_type"}
    )

    ref_meta = pd.read_csv(args.ref_meta, sep="\t")
    ref_meta = ref_meta[["dataset_title", "suspension_type"]].rename(
        columns={"dataset_title": "reference", "suspension_type": "ref_suspension_type"}
    )

    # Join sample results
    sample_df = pd.read_csv(args.sample_results, sep="\t", dtype=READ_DTYPES)
    sample_df = sample_df.merge(study_meta, on="study", how="left")
    sample_df = sample_df.merge(ref_meta, on="reference", how="left")
    sample_df.to_csv(f"{args.outdir}/sample_results_meta.tsv", sep="\t", index=False)

    # Join label results
    label_df = pd.read_csv(args.label_results, sep="\t", dtype=READ_DTYPES)
    label_df = label_df.merge(study_meta, on="study", how="left")
    label_df = label_df.merge(ref_meta, on="reference", how="left")
    label_df.to_csv(f"{args.outdir}/label_results_meta.tsv", sep="\t", index=False)

    print(f"Sample results: {len(sample_df)} rows, "
          f"query_suspension_type null: {sample_df['query_suspension_type'].isna().sum()}, "
          f"ref_suspension_type null: {sample_df['ref_suspension_type'].isna().sum()}")
    print(f"Label results: {len(label_df)} rows, "
          f"query_suspension_type null: {label_df['query_suspension_type'].isna().sum()}, "
          f"ref_suspension_type null: {label_df['ref_suspension_type'].isna().sum()}")


if __name__ == "__main__":
    main()
