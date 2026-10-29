#!/usr/bin/env python3
"""Computational cost tables (input to Figure S3).

Walks a results tree, reads every Nextflow trace.txt with its sibling
params.yaml's scalar values attached, then produces:
  - traces_combined.tsv.gz   (intermediate, full per-task records)
  - comptime_summary.tsv     (per-process mean/sd of duration & memory)

The figure is drawn by bin/standalone/plot_comptime_combined.py from the
human and mouse comptime_summary.tsv files.

Replaces the previous AGGREGATE_TRACES (Python) + PLOT_COMPTIME (R) split.
The R version timed out at 24h on the human run because list.files()
+ read_tsv()/read_yaml() was per-file in R; pandas + ProcessPoolExecutor
slashes that to minutes.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# -- Constants ---------------------------------------------------------------

# Map each Nextflow process (full qualified name) to method + pipeline stage.
# scVI RF and scVI kNN share the upstream MAP_QUERY / SCVI_PREDICT /
# CLASSIFY_ALL processes, so they're lumped here (mirrors plot_comptime.R).
PROCESS_METHOD = {
    "MAP_QUERY":                              "scVI RF/kNN",
    "SCVI_PIPELINE:SCVI_PREDICT":             "scVI RF/kNN",
    "SCVI_PIPELINE:CLASSIFY_ALL":             "scVI RF/kNN",
    "PREPARE_REFERENCES:REF_PROCESS_SEURAT":  "Seurat",
    "SEURAT_PIPELINE:QUERY_PROCESS_SEURAT":   "Seurat",
    "SEURAT_PIPELINE:PREDICT_SEURAT":         "Seurat",
}

PROCESS_STEP = {
    "MAP_QUERY":                              "Query Processing",
    "SCVI_PIPELINE:SCVI_PREDICT":             "Embedding",
    "SCVI_PIPELINE:CLASSIFY_ALL":             "Prediction",
    "PREPARE_REFERENCES:REF_PROCESS_SEURAT":  "Ref Processing",
    "SEURAT_PIPELINE:QUERY_PROCESS_SEURAT":   "Query Processing",
    "SEURAT_PIPELINE:PREDICT_SEURAT":         "Prediction",
}

STEP_ORDER = ["Ref Processing", "Query Processing", "Embedding", "Prediction"]

# Steps whose cost does NOT depend on subsample_ref. Mapping the query into the
# scVI latent space (MAP_QUERY) and building the query Seurat object
# (QUERY_PROCESS_SEURAT) use only the query data, so the upstream pipeline runs
# them once and -resume reuses the same task (identical hash) across every ref
# config. The global hash-dedup therefore keeps one copy per task and tags it
# with one arbitrary subsample_ref, leaving these steps missing from some
# facets. We pool them across subsample_ref and replicate into every facet.
REF_INDEPENDENT_STEPS = {"Query Processing"}

KEYS_TO_DROP = {
    "ref_collections", "ref_keys", "outdir",
    "batch_keys", "relabel_r", "relabel_q",
    "tree_file", "queries_adata",
}

# -- Argparse ----------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all_runs", required=True,
                        help="Path to runs directory containing trace.txt files (recursively)")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--output_prefix", default="comptime",
                        help="Output filename prefix for figures and summary")
    parser.add_argument("--combined_tsv", default="traces_combined.tsv.gz",
                        help="Filename for combined per-task TSV")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Parallel workers for per-file reads")
    if __name__ == "__main__":
        known, _ = parser.parse_known_args()
        return known
    return parser.parse_args()

# -- Aggregation -------------------------------------------------------------

def find_trace_files(root: str) -> list[str]:
    """Walk the tree but stop descending once trace.txt is found at a level.

    The pipeline layout is `<run_dir>/trace.txt` with `<run_dir>/{scvi_*,seurat,refs}/...`
    underneath — those subtrees never contain trace.txt, so descending into them
    is pure wasted I/O on a big results tree."""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if "trace.txt" in filenames:
            out.append(os.path.join(dirpath, "trace.txt"))
            dirnames.clear()  # don't recurse below a directory that already has trace.txt
    return out


# Columns we actually need — anything else is wasted parse time
_TRACE_COLS = ["hash", "name", "status", "duration", "realtime", "peak_rss"]
# Build the regex once so each child process can use it without recompiling
_PROCESS_NAME_RE = re.compile(
    "^(" + "|".join(re.escape(p) for p in PROCESS_METHOD) + r")(\s*\(.*\))?$"
)


def load_one(trace_path: str) -> pd.DataFrame | None:
    """Read one trace.txt, keeping only relevant columns and filtering rows
    to processes we plot. Each file shrinks from ~65k rows to a handful,
    which makes the final concat trivial.

    We keep CACHED rows (they store the original execution's stats) and
    rely on a hash-based dedupe at the global level to prevent over-weighting
    tasks that appear cached in many trace files."""
    try:
        df = pd.read_csv(trace_path, sep="\t", dtype=str, low_memory=False,
                         usecols=lambda c: c in _TRACE_COLS)
    except Exception as e:
        print(f"Warning: could not read {trace_path}: {e}", file=sys.stderr)
        return None
    if df.empty or "name" not in df.columns:
        return None

    df = df[df["name"].str.match(_PROCESS_NAME_RE, na=False)]
    if df.empty:
        return None
    df = df.copy()

    params_path = Path(trace_path).parent / "params.yaml"
    if params_path.exists():
        try:
            with open(params_path) as fh:
                params = yaml.safe_load(fh) or {}
            for key, value in params.items():
                if key in KEYS_TO_DROP:
                    continue
                if isinstance(value, (list, dict)):
                    continue
                df[key] = value
        except Exception as e:
            print(f"Warning: could not parse {params_path}: {e}", file=sys.stderr)
    return df


def aggregate_traces(all_runs: str, workers: int) -> pd.DataFrame:
    print(f"Scanning {all_runs} for trace.txt files...", flush=True)
    trace_files = find_trace_files(all_runs)
    print(f"Found {len(trace_files)} trace.txt files", flush=True)
    if not trace_files:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, df in enumerate(pool.map(load_one, trace_files, chunksize=8), 1):
            if df is not None:
                frames.append(df)
            if i % 500 == 0:
                print(f"  processed {i}/{len(trace_files)}", flush=True)

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)

    # Global dedupe by Nextflow task hash. A given task hash represents one
    # unique execution; if it shows up cached in many trace files (because of
    # -resume), we'd otherwise over-weight it. Keep the first occurrence.
    if "hash" in combined.columns:
        before = len(combined)
        combined = combined.drop_duplicates(subset=["hash"], keep="first")
        print(f"Deduped by task hash: {len(combined)}/{before} rows kept", flush=True)
    return combined

# -- Conversion --------------------------------------------------------------

_TIME_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")

def convert_time_to_hours(x) -> float:
    """Parse Nextflow time strings (e.g. '1h30m45.2s', '200ms') to hours."""
    if pd.isna(x) or x == "-" or x == "":
        return np.nan
    s = str(x).lower().replace(" ", "")
    total_seconds = 0.0
    for value, unit in _TIME_RE.findall(s):
        v = float(value)
        if unit == "h":
            total_seconds += v * 3600
        elif unit == "m":
            total_seconds += v * 60
        elif unit == "s":
            total_seconds += v
        elif unit == "ms":
            total_seconds += v / 1000
    return total_seconds / 3600


_MEMORY_RE = re.compile(r"([\d.]+)\s*(KB|MB|GB|TB|B)?", re.IGNORECASE)
_MEMORY_TO_GB = {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1, "TB": 1024}

def convert_memory_to_gb(x) -> float:
    """Parse Nextflow memory strings ('704.2 MB', '13.2 GB', '1.5 KB') to GB.

    The previous version blindly did `value / 1024` assuming MB, which silently
    underestimated GB-scale values by 1024×. Now the unit suffix is honored;
    bare numbers default to MB to preserve the old behavior."""
    if pd.isna(x) or x == "-" or x == "":
        return np.nan
    m = _MEMORY_RE.search(str(x))
    if not m:
        return np.nan
    value = float(m.group(1))
    unit = (m.group(2) or "MB").upper()
    return value * _MEMORY_TO_GB[unit]

# -- Plotting ----------------------------------------------------------------

def summarise(reports: pd.DataFrame) -> pd.DataFrame:
    # Rows are already filtered to status=COMPLETED and to relevant processes
    # in load_one(); no need to refilter here.
    if "duration" in reports.columns:
        reports["duration_hours"] = reports["duration"].map(convert_time_to_hours)
    if "realtime" in reports.columns:
        reports["realtime_hours"] = reports["realtime"].map(convert_time_to_hours)
    # peak_rss is resident memory — the right metric for SLURM --mem sizing.
    # peak_vmem (virtual address space) can be 10-20x larger and misleading.
    if "peak_rss" in reports.columns:
        reports["memory_gb"] = reports["peak_rss"].map(convert_memory_to_gb)

    # "PIPELINE:PROCESS_NAME (sample)" -> "PIPELINE:PROCESS_NAME"
    reports["process"] = reports["name"].str.replace(r"\s*\(.*\)$", "", regex=True).str.strip()
    reports = reports[reports["process"].isin(PROCESS_METHOD)].copy()
    if reports.empty:
        raise SystemExit("No relevant (COMPLETED) processes found in trace data")

    reports["method"] = reports["process"].map(PROCESS_METHOD)
    reports["step"]   = reports["process"].map(PROCESS_STEP)

    def _agg(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        return frame.groupby(group_cols, dropna=False).agg(
            mean_duration=("duration_hours", "mean"),
            sd_duration  =("duration_hours", "std"),
            mean_realtime=("realtime_hours", "mean"),
            sd_realtime  =("realtime_hours", "std"),
            mean_memory  =("memory_gb",      "mean"),
            sd_memory    =("memory_gb",      "std"),
            count        =("process",        "size"),
        ).reset_index()

    base_cols = ["process", "method", "step"]
    if "subsample_ref" in reports.columns:
        ref_levels = reports["subsample_ref"].dropna().unique().tolist()
        ref_dep = reports[~reports["step"].isin(REF_INDEPENDENT_STEPS)]
        ref_ind = reports[reports["step"].isin(REF_INDEPENDENT_STEPS)]
        parts = []
        if not ref_dep.empty:
            parts.append(_agg(ref_dep, base_cols + ["subsample_ref"]))
        if not ref_ind.empty:
            # Pool ref-independent steps over subsample_ref (one stat per task,
            # not three arbitrarily-bucketed fragments), then replicate that
            # single stat into every observed ref level so the step shows up in
            # all facets.
            pooled = _agg(ref_ind, base_cols)
            if ref_levels:
                parts.append(pd.concat(
                    [pooled.assign(subsample_ref=lvl) for lvl in ref_levels],
                    ignore_index=True))
            else:
                parts.append(pooled)
        agg = pd.concat(parts, ignore_index=True) if parts else _agg(reports, base_cols)
    else:
        agg = _agg(reports, base_cols)

    numeric_cols = agg.select_dtypes(include="number").columns
    agg[numeric_cols] = agg[numeric_cols].fillna(0)
    agg["step_idx"] = agg["step"].map({s: i for i, s in enumerate(STEP_ORDER)})
    return agg


def main():
    args = parse_arguments()
    os.makedirs(args.outdir, exist_ok=True)

    reports = aggregate_traces(args.all_runs, args.workers)

    combined_path = os.path.join(args.outdir, args.combined_tsv)
    if reports.empty:
        # Write empty artifacts so the Nextflow process doesn't fail
        pd.DataFrame().to_csv(combined_path, sep="\t", index=False, compression="gzip")
        raise SystemExit("No trace data found")

    reports.to_csv(combined_path, sep="\t", index=False, compression="gzip")
    print(f"Wrote combined per-task TSV: {combined_path} (shape {reports.shape})", flush=True)

    stats = summarise(reports)
    summary_path = os.path.join(args.outdir, f"{args.output_prefix}_summary.tsv")
    stats.drop(columns=["step_idx"]).to_csv(summary_path, sep="\t", index=False)
    print(f"Wrote summary: {summary_path} ({len(stats)} rows)", flush=True)
    print(stats.to_string(index=False))

    print("Done!", flush=True)


if __name__ == "__main__":
    main()
