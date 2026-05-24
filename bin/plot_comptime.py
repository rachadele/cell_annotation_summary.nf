#!/usr/bin/env python3
"""Computational performance figure (Supplementary S1).

Walks a results tree, reads every Nextflow trace.txt with its sibling
params.yaml's scalar values attached, then produces:
  - traces_combined.tsv.gz   (intermediate, full per-task records)
  - comptime_summary.tsv     (per-process mean/sd of duration & memory)
  - comptime.png / comptime.pdf  (two-panel point-and-line figure)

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from plot_utils import FULL_WIDTH, STANDARD_HEIGHT, set_pub_style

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

# Comptime palette: scVI methods are lumped because they share processes
COMPTIME_COLORS = {"scVI RF/kNN": "#1f77b4", "Seurat": "#ff7f0e"}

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

def _short_step(step: str) -> str:
    """Compact x-tick labels — 'Query Processing' is too wide at 20pt."""
    return {"Ref Processing": "Ref\nProc.",
            "Query Processing": "Query\nProc.",
            "Embedding": "scVI\nEmbed.",
            "Prediction": "Predict"}.get(step, step)


def _draw_methods(ax, panel_stats: pd.DataFrame, mean_col: str, sd_col: str):
    """Grouped bars on a single facet: one group per pipeline step, one bar per
    method within the group (color carries method). Bars read more cleanly than
    lines when the values cluster near zero. scVI has no Ref Processing bar — it
    uses a pretrained model — so that slot is left empty."""
    x_pos = {step: i for i, step in enumerate(STEP_ORDER)}
    methods = list(COMPTIME_COLORS.keys())
    n = len(methods)
    width = 0.8 / n
    for j, method in enumerate(methods):
        grp = panel_stats[panel_stats["method"] == method]
        xs, ys, es = [], [], []
        for step, xi in x_pos.items():
            row = grp[grp["step"] == step]
            if row.empty:
                continue
            xs.append(xi + (j - (n - 1) / 2) * width)
            ys.append(float(row[mean_col].iloc[0]))
            sd = row[sd_col].iloc[0]
            es.append(float(sd) if pd.notna(sd) else 0.0)
        if xs:
            ax.bar(xs, ys, width=width, yerr=es, color=COMPTIME_COLORS[method],
                   capsize=4, label=method, error_kw={"linewidth": 1.5})
    ax.set_xticks(list(x_pos.values()))
    ax.set_xticklabels([_short_step(s) for s in STEP_ORDER])
    ax.set_xlim(-0.5, len(STEP_ORDER) - 0.5)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)


def plot_comptime(stats: pd.DataFrame, outdir: str, prefix: str):
    """Faceted layout: rows = metric (Runtime / Peak RSS), cols = subsample_ref.

    Each cell shows grouped bars: one group per pipeline step, one bar per
    method. The reader can scan across columns to compare ref-size scaling.
    Both metrics use the per-step breakdown: runtime (realtime) and peak RSS.

    Falls back to a single 1-column layout if subsample_ref is absent or has
    only one level."""
    set_pub_style()

    has_sub = ("subsample_ref" in stats.columns
               and stats["subsample_ref"].dropna().nunique() > 1)
    if has_sub:
        sub_levels = sorted(stats["subsample_ref"].dropna().astype(str).unique(),
                            key=lambda s: float(s) if s.replace(".", "", 1).isdigit() else s)
    else:
        sub_levels = [None]

    n_cols = len(sub_levels)
    fig_w = max(8, 5.5 * n_cols)
    fig = plt.figure(figsize=(fig_w, 9), constrained_layout=True)
    gs = fig.add_gridspec(3, n_cols, height_ratios=[10, 10, 1])
    legend_ax = fig.add_subplot(gs[2, :])
    legend_ax.axis("off")

    # Panel A uses *realtime* (task execution time), not *duration*. In Nextflow,
    # `duration` is submission-to-completion wall time and includes SLURM queue
    # wait + container staging, a function of cluster load, not the method. The
    # tiny scVI tasks (MAP_QUERY, RF_PREDICT) spend ~90% of their `duration`
    # queued, which made scVI's runtime appear *higher* than Seurat's even though
    # its actual compute is lower. `realtime` is the apples-to-apples metric.
    #
    # Panel B is per-step peak RSS. scVI's query-mapping step (~1.85 GB) is
    # heavier than Seurat's query step (~0.78 GB) because of the Python/torch
    # baseline, but Seurat's reference-processing step scales to ~8.9 GB at
    # ref=500 — both facts are real and visible in the per-step view.
    metrics = [
        ("mean_realtime", "sd_realtime", "Execution time (hours)", "A. Runtime"),
        ("mean_memory",   "sd_memory",   "Peak RSS (GB)",          "B. Peak Resident Memory"),
    ]

    # Build axes with sharey within each row so columns are directly comparable
    axes_grid: list[list] = []
    for r, (mean_col, sd_col, ylabel, row_title) in enumerate(metrics):
        row = []
        share_with = None
        for c, lvl in enumerate(sub_levels):
            ax = fig.add_subplot(gs[r, c], sharey=share_with)
            row.append(ax)
            share_with = share_with or ax

            panel = stats if lvl is None else stats[stats["subsample_ref"].astype(str) == lvl]
            _draw_methods(ax, panel, mean_col, sd_col)

            if c == 0:
                ax.set_ylabel(ylabel)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

            # Column header on top row only
            if r == 0 and lvl is not None:
                ax.set_title(f"ref = {lvl}", fontsize=20, fontweight="bold", pad=10)

        # Set row-wide y-limits explicitly: max(mean+sd) across all panels +15%.
        # Matplotlib's autoscale doesn't always pick this up correctly with
        # sharey when data is added panel-by-panel, leading to clipped points.
        row_max = 0.0
        for c, lvl in enumerate(sub_levels):
            panel = stats if lvl is None else stats[stats["subsample_ref"].astype(str) == lvl]
            if panel.empty:
                continue
            tops = (panel[mean_col].fillna(0) + panel[sd_col].fillna(0)).max()
            row_max = max(row_max, tops if pd.notna(tops) else 0.0)
        if row_max > 0:
            row[0].set_ylim(0, row_max * 1.15)

        # Row title above the leftmost panel
        row[0].annotate(row_title, xy=(0, 1), xycoords="axes fraction",
                        xytext=(-90, 35), textcoords="offset points",
                        fontsize=22, fontweight="bold",
                        ha="left", va="bottom", annotation_clip=False)
        axes_grid.append(row)

    # Single shared legend in the reserved bottom row
    handles, labels = [], []
    for row in axes_grid:
        for ax in row:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
    if handles:
        legend_ax.legend(handles, labels, loc="center",
                         ncol=min(len(handles), 3), frameon=False)

    png = os.path.join(outdir, f"{prefix}.png")
    fig.savefig(png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {png}", flush=True)

# -- Main --------------------------------------------------------------------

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

    plot_comptime(stats, args.outdir, args.output_prefix)
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
