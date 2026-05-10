#!/usr/bin/env python3
"""
generate_results_summary.py

Reads evaluation outputs for old-pipeline results (scvi + seurat) and writes a
structured markdown summary.

Usage:
    python bin/generate_results_summary.py \
        --base_dir 2024-07-01 \
        --outfile docs/results_summary.md
"""

import argparse
import glob
import math
import os

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KEY_ORDER = ["global", "family", "class", "subclass"]

REF_SHORT = {
    "whole cortex": "Whole cortex",
    "An integrated transcriptomic and epigenomic atlas of mouse primary motor cortex cell types": "Motor cortex",
    "Single-cell RNA-seq for all cortical  hippocampal regions 10x": "Cortical+Hipp. 10x",
    "Single-cell RNA-seq for all cortical  hippocampal regions SMART-Seq v4": "Cortical+Hipp. SSv4",
    "Single-cell RNA-seq for all cortical & hippocampal regions (10x)": "Cortical+Hipp. 10x",
    "Single-cell RNA-seq for all cortical & hippocampal regions (SMART-Seq v4)": "Cortical+Hipp. SSv4",
    "Human Multiple Cortical Areas SMART-seq": "Human MC SMART-seq",
    "Whole Taxonomy - MTG Seattle Alzheimers Disease Atlas SEA-AD": "SEA-AD MTG",
    "Whole Taxonomy - DLPFC Seattle Alzheimers Disease Atlas SEA-AD": "SEA-AD DLPFC",
    "Dissection Angular gyrus AnG": "Dissection AnG",
    "Dissection Anterior cingulate cortex ACC": "Dissection ACC",
    "Dissection Dorsolateral prefrontal cortex DFC": "Dissection DFC",
    "Dissection Primary auditory cortexA1": "Dissection A1",
    "Dissection Primary somatosensory cortex S1": "Dissection S1",
    "Dissection Primary visual cortexV1": "Dissection V1",
}

# Covariate column name → EMM file stem
COVARIATE_FILES = {
    "treatment_state": "treatment_emmeans_summary.tsv",
    "sex":             "sex_emmeans_summary.tsv",
    "disease_state":   "disease_state_emmeans_summary.tsv",
    "region_match":    "region_match_emmeans_summary.tsv",
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)


def shorten_ref(name):
    if name in REF_SHORT:
        return REF_SHORT[name]
    if len(str(name)) > 35:
        return str(name)[:34] + "…"
    return str(name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_optional(path):
    if os.path.exists(path):
        return pd.read_csv(path, sep="\t")
    gz = path + ".gz"
    if os.path.exists(gz):
        return pd.read_csv(gz, sep="\t")
    return None


def find_models_dir(base):
    pattern = os.path.join(base, "aggregated_models", "*", "files")
    matches = glob.glob(pattern)
    return matches[0] if matches else None


def find_model_formula(base):
    pattern = os.path.join(base, "aggregated_models", "*")
    matches = [m for m in glob.glob(pattern) if os.path.isdir(m)]
    if matches:
        return os.path.basename(matches[0]).replace("_", " ").replace("~", "~")
    return "unknown"


def detect_organism(path):
    if "mus_musculus" in path:
        return "mus_musculus"
    if "homo_sapiens" in path:
        return "homo_sapiens"
    return "unknown"


def detect_pipeline(base):
    """Return 'new' if scvi_rf or scvi_knn are present, else 'old'."""
    path = os.path.join(base, "aggregated_results", "files", "sample_results_summary.tsv")
    if not os.path.exists(path):
        path = path + ".gz"
    df = load_optional(path)
    if df is None or "method" not in df.columns:
        return "old"
    methods = set(df["method"].dropna().unique())
    if methods & {"scvi_rf", "scvi_knn"}:
        return "new"
    return "old"


def discover_datasets(base_dir):
    pattern = os.path.join(base_dir, "*/100/dataset_id/SCT/gap_false")
    matches = sorted(glob.glob(pattern))
    datasets = []
    for m in matches:
        parts = m.split(os.sep)
        base_parts = base_dir.rstrip(os.sep).split(os.sep)
        name = parts[len(base_parts)]
        datasets.append((name, m))
    return datasets


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_emmean(row):
    return f"{row['response']:.3f} [{row['asymp.LCL']:.3f}–{row['asymp.UCL']:.3f}]"


def df_to_md_table(df):
    cols = df.columns.tolist()
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    rows   = ["| " + " | ".join(str(v) for v in r) + " |" for _, r in df.iterrows()]
    return "\n".join([header, sep] + rows)


def classify_failure_mode(prec, rec, std_f1):
    modes = []
    if prec > 0.80 and rec < 0.50:
        modes.append("Label escape")
    elif prec < 0.50 and rec > 0.70:
        modes.append("Over-prediction")
    elif prec < 0.50 and rec < 0.50:
        modes.append("Coverage failure")
    if std_f1 > 0.20:
        modes.append("Study variance")
    return "; ".join(modes) if modes else "—"


# ---------------------------------------------------------------------------
# Section generators
# ---------------------------------------------------------------------------

def section_study_cohort(base, organism):
    path = os.path.join(base, "aggregated_results", "files", "study_factor_summary.tsv")
    df = load_optional(path)
    if df is None:
        return ""

    # Select display columns based on what's present
    priority = ["study", "treatment", "disease", "sex", "query_region",
                "number query samples", "number cells", "number unique subclasses"]
    cols = [c for c in priority if c in df.columns]
    tbl = df[cols].copy()
    tbl.columns = [c.replace("number query samples", "Samples")
                    .replace("number cells", "Cells")
                    .replace("number unique subclasses", "Subclasses")
                    .replace("query_region", "Region")
                   for c in tbl.columns]

    return df_to_md_table(tbl) + "\n"


def section_method_comparison(models_dir):
    if models_dir is None:
        return ""
    df = load_optional(os.path.join(models_dir, "method_emmeans_summary.tsv"))
    if df is None:
        return ""

    keys_present = [k for k in KEY_ORDER if k in df["key"].values]
    records = []
    for key in keys_present:
        sub = df[df["key"] == key]
        row = {"key": key}
        for _, r in sub.iterrows():
            row[r["method"]] = fmt_emmean(r)
        records.append(row)

    return df_to_md_table(pd.DataFrame(records).fillna("—")) + "\n"


def section_method_contrasts(models_dir):
    if models_dir is None:
        return ""
    df = load_optional(os.path.join(models_dir, "method_emmeans_estimates.tsv"))
    if df is None:
        return ""

    keys_present = [k for k in KEY_ORDER if k in df["key"].values]
    chunks = []
    for key in keys_present:
        sub = df[df["key"] == key][["contrast", "odds.ratio", "p.value"]].copy()
        sub.insert(0, "key", key)
        sub["odds.ratio"] = sub["odds.ratio"].round(3)
        def fmt_pval(p):
            if pd.isna(p):
                return "—"
            if p == 0:
                return "< 1e-300"
            if p < 0.001:
                return f"< 1e{int(math.floor(math.log10(p)))+1}"
            return f"{p:.3f}"
        sub["p.value"] = sub["p.value"].apply(fmt_pval)
        chunks.append(sub)

    return df_to_md_table(pd.concat(chunks, ignore_index=True)) + "\n"


def section_cutoff_sensitivity(models_dir):
    if models_dir is None:
        return ""
    df = load_optional(os.path.join(models_dir, "method_cutoff_effects.tsv"))
    if df is None:
        return ""

    # Detect F1 column name (fit or response)
    f1_col = "fit" if "fit" in df.columns else "response"
    keys_present = [k for k in KEY_ORDER if k in df["key"].values]
    chunks = []
    for key in keys_present:
        sub = df[df["key"] == key].copy()
        pivot = sub.pivot_table(index="cutoff", columns="method", values=f1_col).reset_index()
        pivot.columns.name = None
        pivot.insert(0, "key", key)
        pivot["cutoff"] = pivot["cutoff"].round(2)
        for col in pivot.columns[2:]:
            pivot[col] = pivot[col].round(3)
        chunks.append(pivot)

    return df_to_md_table(pd.concat(chunks, ignore_index=True)) + "\n"


def section_reference_comparison(models_dir):
    if models_dir is None:
        return ""
    df = load_optional(os.path.join(models_dir, "reference_method_emmeans_summary.tsv"))
    if df is None:
        return ""

    df["ref_short"] = df["reference"].apply(shorten_ref)
    keys_present = [k for k in KEY_ORDER if k in df["key"].values]
    chunks = []
    for key in keys_present:
        sub = df[df["key"] == key].copy()
        pivot = sub.pivot_table(index="ref_short", columns="method", values="response").reset_index()
        pivot.columns.name = None
        pivot.insert(0, "key", key)
        for col in pivot.columns[2:]:
            pivot[col] = pivot[col].round(3)
        chunks.append(pivot)

    return df_to_md_table(pd.concat(chunks, ignore_index=True)) + "\n"


def section_subsample_ref(models_dir):
    if models_dir is None:
        return ""
    df = load_optional(os.path.join(models_dir, "subsample_ref_emmeans_summary.tsv"))
    if df is None:
        return ""

    keys_present = [k for k in KEY_ORDER if k in df["key"].values]
    records = []
    for key in keys_present:
        sub = df[df["key"] == key]
        for _, r in sub.iterrows():
            records.append({
                "key": key,
                "subsample_ref": r["subsample_ref"],
                "EMM": f"{r['response']:.3f} [{r['asymp.LCL']:.3f}–{r['asymp.UCL']:.3f}]",
            })

    return df_to_md_table(pd.DataFrame(records)) + "\n"


def section_covariates(models_dir):
    if models_dir is None:
        return ""
    lines = []
    for covariate, fname in COVARIATE_FILES.items():
        path = os.path.join(models_dir, fname)
        df = load_optional(path)
        if df is None:
            continue

        # Covariate column is whatever is not key/SE/df/response/asymp.*
        fixed_cols = {"response", "SE", "df", "asymp.LCL", "asymp.UCL", "key"}
        cov_col = next((c for c in df.columns if c not in fixed_cols), None)
        if cov_col is None:
            continue

        keys_present = [k for k in KEY_ORDER if k in df["key"].values]
        records = []
        for key in keys_present:
            sub = df[df["key"] == key]
            for _, r in sub.iterrows():
                records.append({
                    "key": key,
                    covariate: r[cov_col] if cov_col in r.index else r.iloc[0],
                    "EMM": f"{r['response']:.3f} [{r['asymp.LCL']:.3f}–{r['asymp.UCL']:.3f}]",
                })

        if records:
            lines.append(f"**{covariate}**\n")
            lines.append(df_to_md_table(pd.DataFrame(records)) + "\n")

    return "\n".join(lines)


def section_study_variance(sv_path, base=None):
    """Reads the dedicated study_variance_summary.tsv produced by the
    STUDY_VARIANCE pipeline module. Single source on every branch — no
    fallback. Returns (core_md, tables_md) tuple. Core has a per-key
    summary (count of hard labels + worst examples); tables has the full
    per-config table. Returns (None, None) if the TSV is missing so
    dataset_section can emit a "Not available" placeholder."""
    df = load_optional(sv_path)
    if df is None:
        return None, None

    df_cut = df[df["cutoff"] == 0.0].copy()
    if df_cut.empty:
        return "", ""

    keys_present = [k for k in KEY_ORDER if k in df_cut["key"].values]
    has_prec_rec = "mean_precision" in df_cut.columns and "mean_recall" in df_cut.columns

    core_lines = []
    table_lines = []
    for key in keys_present:
        sub = df_cut[df_cut["key"] == key].copy()

        hard = sub[(sub["mean_f1"] < 0.75) | (sub["std_f1"] > 0.20)].sort_values("mean_f1")
        if hard.empty:
            continue
        cols = ["label", "n_studies", "mean_f1", "std_f1"]
        if has_prec_rec:
            cols += ["mean_precision", "mean_recall"]
        tbl = hard[cols].copy()
        tbl.insert(0, "key", key)
        for c in ["mean_f1", "std_f1", "mean_precision", "mean_recall"]:
            if c in tbl.columns:
                tbl[c] = tbl[c].round(3)
        if has_prec_rec:
            tbl["failure_mode"] = [
                classify_failure_mode(r["mean_precision"], r["mean_recall"], r["std_f1"])
                for _, r in hard.iterrows()
            ]

        # Core: aggregate to one row per label (worst-case across configs)
        # and show top 10. Full per-config table goes to summary_tables.md.
        per_label = (hard.groupby("label", observed=True)
                         .agg(n_configs=("label", "size"),
                              n_studies=("n_studies", "max"),
                              worst_mean_f1=("mean_f1", "min"),
                              worst_std_f1=("std_f1", "max"))
                         .reset_index()
                         .sort_values("worst_mean_f1"))
        for c in ["worst_mean_f1", "worst_std_f1"]:
            per_label[c] = per_label[c].round(3)
        n_hard_labels = per_label.shape[0]
        n_hard_rows = hard.shape[0]
        core_lines.append(
            f"**{key} — {n_hard_labels} label(s) flagged "
            f"(mean F1 < 0.75 or std > 0.20) across {n_hard_rows} config(s); "
            f"worst case per label, top 10:**\n"
        )
        core_lines.append(df_to_md_table(per_label.head(10)) + "\n")

        table_lines.append(f"**{key} — full hard-label table (one row per config):**\n")
        table_lines.append(df_to_md_table(tbl) + "\n")

    core_md = "\n".join(core_lines)
    tables_md = "\n".join(table_lines)
    if tables_md:
        tables_md = ("_See summary.md → Study Variance for the per-label worst-case "
                     "summary._\n\n") + tables_md
    return core_md, tables_md


def section_macro_vs_label_conflict(base, models_dir):
    """Compare per-query macro F1 (sample_results_summary) against the mean of
    per-label F1 means (label_cutoff_summary). Flag method-ordering disagreements."""
    sr = load_optional(os.path.join(base, "aggregated_results", "files",
                                     "sample_results_summary.tsv.gz"))
    lcs = load_optional(os.path.join(base, "cutoff_plots", "label_f1_plots",
                                      "label_cutoff_summary.tsv"))
    if sr is None or lcs is None:
        return ""

    sr_c = sr[sr["cutoff"] == 0.0]
    lcs_c = lcs[lcs["cutoff"] == 0.0]
    if sr_c.empty or lcs_c.empty:
        return ""

    rows = []
    for key in KEY_ORDER:
        sr_k = sr_c[sr_c["key"] == key]
        lcs_k = lcs_c[lcs_c["key"] == key]
        if sr_k.empty or lcs_k.empty:
            continue
        per_query = (sr_k.groupby("method")["macro_f1_mean"]
                     .mean().reset_index()
                     .rename(columns={"macro_f1_mean": "per_query_macro"}))
        per_label = (lcs_k.groupby(["method", "label"])["f1_score_mean"]
                     .mean().reset_index()
                     .groupby("method")["f1_score_mean"]
                     .mean().reset_index()
                     .rename(columns={"f1_score_mean": "mean_of_label_means"}))
        merged = per_query.merge(per_label, on="method")
        merged.insert(0, "key", key)
        for c in ["per_query_macro", "mean_of_label_means"]:
            merged[c] = merged[c].round(3)
        merged["delta"] = (merged["per_query_macro"] - merged["mean_of_label_means"]).round(3)
        rows.append(merged)

    if not rows:
        return ""
    out = pd.concat(rows, ignore_index=True)

    # Flag ordering disagreements per key
    flags = []
    for key in out["key"].unique():
        k = out[out["key"] == key]
        order_pq = list(k.sort_values("per_query_macro", ascending=False)["method"])
        order_lm = list(k.sort_values("mean_of_label_means", ascending=False)["method"])
        if order_pq != order_lm:
            flags.append(f"- **{key}**: per-query ranks {order_pq} vs per-label-mean ranks {order_lm}.")

    md = df_to_md_table(out) + "\n"
    md += ("_Per-query macro F1 implicitly weights labels by their query abundance; "
           "mean of per-label means weights all labels equally. Disagreement on method "
           "ordering signals that one method dominates on abundant labels while another "
           "wins on rarer ones._\n")
    if flags:
        md += "\n**Method-ordering disagreements:**\n" + "\n".join(flags) + "\n"
    else:
        md += "\nNo method-ordering disagreements detected.\n"
    return md


def section_label_failure_modes(base):
    """Per-key failure-mode classification of cell types using mean precision /
    recall at cutoff=0 from label_cutoff_summary.tsv (averaged over methods,
    references, subsample_ref). Categories: Label escape (high P, low R),
    Over-prediction (low P, high R), Coverage failure (both low)."""
    lcs = load_optional(os.path.join(base, "cutoff_plots", "label_f1_plots",
                                      "label_cutoff_summary.tsv"))
    if lcs is None:
        return ""
    if not {"precision_mean", "recall_mean", "f1_score_mean"}.issubset(lcs.columns):
        return ""

    sub = lcs[lcs["cutoff"] == 0.0].copy()
    if sub.empty:
        return ""

    agg = (sub.groupby(["key", "label"])
           [["f1_score_mean", "precision_mean", "recall_mean"]]
           .mean().reset_index())

    rows = []
    for _, r in agg.iterrows():
        mode = classify_failure_mode(r["precision_mean"], r["recall_mean"], 0.0)
        if mode == "—":
            continue
        rows.append({
            "key": r["key"], "label": r["label"], "mode": mode,
            "F1": round(r["f1_score_mean"], 3),
            "precision": round(r["precision_mean"], 3),
            "recall": round(r["recall_mean"], 3),
        })
    if not rows:
        return "No failure modes detected at cutoff=0.\n"

    df = pd.DataFrame(rows)
    df["key_order"] = df["key"].map({k: i for i, k in enumerate(KEY_ORDER)})
    df = df.sort_values(["key_order", "mode", "F1"]).drop(columns=["key_order"])
    return df_to_md_table(df) + "\n"


def section_pareto(pareto_path):
    df = load_optional(pareto_path)
    if df is None:
        return ""

    pareto = df[df["pareto"] == True].copy() if "pareto" in df.columns else df
    if "reference" in pareto.columns:
        pareto["reference"] = pareto["reference"].apply(shorten_ref)

    cols = [c for c in ["key", "method", "method_display", "reference", "subsample_ref",
                         "mean_f1", "total_duration_hrs", "total_memory_gb"] if c in pareto.columns]
    tbl = pareto[cols].copy()
    for c in ["mean_f1", "total_duration_hrs", "total_memory_gb"]:
        if c in tbl.columns:
            tbl[c] = tbl[c].round(3)

    return df_to_md_table(tbl) + "\n"


def section_pareto_narrative(pareto_path):
    """Per-key prose summarising the F1 vs compute trade-off using the
    Pareto-optimal configs from config_pareto_table.tsv. Identifies the
    cheapest Pareto config, the best-F1 config, and quantifies the
    F1-vs-hours trade-off between them so the recommendation can cite it
    directly."""
    df = load_optional(pareto_path)
    if df is None or "pareto" not in df.columns:
        return ""

    pareto = df[df["pareto"] == True].copy()
    if pareto.empty:
        return ""
    pareto["ref_short"] = pareto["reference"].apply(shorten_ref)

    def fmt_config(r):
        method = r.get("method_display", r.get("method", ""))
        return f"**{method} / {r['ref_short']} / ss={int(r['subsample_ref'])}**"

    lines = []
    for key in KEY_ORDER:
        sub = pareto[pareto["key"] == key].sort_values("mean_f1")
        if sub.empty:
            continue
        cheapest = sub.loc[sub["total_duration_hrs"].idxmin()]
        best     = sub.loc[sub["mean_f1"].idxmax()]
        n = len(sub)

        f1_lo, f1_hi = sub["mean_f1"].min(), sub["mean_f1"].max()
        h_lo, h_hi   = sub["total_duration_hrs"].min(), sub["total_duration_hrs"].max()

        if cheapest.name == best.name:
            lines.append(
                f"- **{key}**: {n} Pareto-optimal config{'s' if n != 1 else ''}; "
                f"{fmt_config(cheapest)} dominates "
                f"(F1={cheapest['mean_f1']:.3f}, {cheapest['total_duration_hrs']:.2f} h)."
            )
        else:
            df1 = best["mean_f1"] - cheapest["mean_f1"]
            dh  = best["total_duration_hrs"] - cheapest["total_duration_hrs"]
            lines.append(
                f"- **{key}**: {n} Pareto-optimal configs span F1 "
                f"{f1_lo:.3f}–{f1_hi:.3f} and {h_lo:.2f}–{h_hi:.2f} hours. "
                f"Cheapest: {fmt_config(cheapest)} (F1={cheapest['mean_f1']:.3f}, "
                f"{cheapest['total_duration_hrs']:.2f} h). "
                f"Best F1: {fmt_config(best)} (F1={best['mean_f1']:.3f}, "
                f"{best['total_duration_hrs']:.2f} h) — "
                f"+{df1:.3f} F1 costs +{dh:.2f} h."
            )

    return "\n".join(lines) + "\n" if lines else ""


def section_comptime(comptime_path):
    df = load_optional(comptime_path)
    if df is None:
        return ""

    cols = [c for c in ["method", "step", "subsample_ref", "mean_duration", "mean_memory"]
            if c in df.columns]
    tbl = df[cols].copy()
    for c in ["mean_duration", "mean_memory"]:
        if c in tbl.columns:
            tbl[c] = tbl[c].round(3)

    return df_to_md_table(tbl) + "\n"


def section_reference_coverage(organism, pipeline="old"):
    if organism == "mus_musculus":
        subdir = "tabulamuris-mus-musculus"
        org_prefix = "mus_musculus"
    elif pipeline == "old":
        subdir = "no-ma-et-al-homo-sapiens"
        org_prefix = "homo_sapiens"
    else:
        subdir = "ma-et-al-homo-sapiens"
        org_prefix = "homo_sapiens"

    coverage_base = os.path.join(PROJECT_DIR, "assets", "ref_coverage", subdir)
    lines = []
    for key in KEY_ORDER:
        path = os.path.join(coverage_base, f"{org_prefix}_{key}_ref_support.tsv")
        df = load_optional(path)
        if df is None:
            continue
        # First column is the label, rest are references
        df = df.copy()
        label_col = df.columns[0]
        ref_cols = df.columns[1:]
        short_cols = {c: shorten_ref(c) for c in ref_cols}
        df = df.rename(columns=short_cols)
        # Convert float to int where possible
        for c in df.columns[1:]:
            df[c] = df[c].apply(lambda x: int(x) if pd.notna(x) and float(x) == int(float(x)) else x)
        lines.append(f"**{key}**\n")
        lines.append(df_to_md_table(df) + "\n")

    return "\n".join(lines) if lines else ""



def section_reference_ranking(models_dir):
    """Rank references by mean EMM across all methods and taxonomy keys."""
    if models_dir is None:
        return ""
    ref_method = load_optional(os.path.join(models_dir, "reference_method_emmeans_summary.tsv"))
    if ref_method is None:
        return ""

    ref_method["ref_short"] = ref_method["reference"].apply(shorten_ref)
    mean_emm = (ref_method.groupby("ref_short")["response"]
                .mean().reset_index()
                .rename(columns={"response": "mean_emm", "ref_short": "reference"})
                .sort_values("mean_emm", ascending=False))
    mean_emm["mean_emm"] = mean_emm["mean_emm"].round(3)
    return df_to_md_table(mean_emm) + "\n"


def section_label_cutoff_sensitivity(base):
    """Returns (core_md, tables_md). core has top-5 most cutoff-sensitive +
    low-F1 labels per key; tables has the full label × method matrix per key."""
    path = os.path.join(base, "cutoff_plots", "label_f1_plots", "label_cutoff_summary.tsv")
    df = load_optional(path)
    if df is None:
        return "", ""

    cutoffs_show = [0.0, 0.25, 0.50, 0.75]
    core_lines = []
    tbl_lines = []
    for key in KEY_ORDER:
        sub = df[df["key"] == key].copy()
        if sub.empty:
            continue
        grp = sub.groupby(["label", "method", "cutoff"])["f1_score_mean"].mean().reset_index()
        pivot = grp.pivot_table(index=["label", "method"], columns="cutoff",
                                values="f1_score_mean").reset_index()
        pivot.columns.name = None
        available = [c for c in cutoffs_show if c in pivot.columns]
        col_names = {c: f"F1({c})" for c in available}
        pivot = pivot.rename(columns=col_names)
        display_cols = ["label", "method"] + [f"F1({c})" for c in available]
        pivot = pivot[[c for c in display_cols if c in pivot.columns]]
        for c in display_cols[2:]:
            if c in pivot.columns:
                pivot[c] = pivot[c].round(3)
        f1_0_col = "F1(0.0)" if "F1(0.0)" in pivot.columns else display_cols[2]
        pivot = pivot.sort_values(f1_0_col, ascending=False)

        # FULL TABLE -> tables file
        tbl_lines.append(f"### {key.capitalize()}\n")
        tbl_lines.append(df_to_md_table(pivot.reset_index(drop=True)) + "\n")

        # CORE: top 5 most cutoff-sensitive + low-F1 labels
        if "F1(0.0)" in pivot.columns and "F1(0.75)" in pivot.columns:
            pivot_sens = pivot.copy()
            pivot_sens["Drop"] = (pivot_sens["F1(0.0)"] - pivot_sens["F1(0.75)"]).round(3)
            top5 = (pivot_sens.groupby("method", group_keys=False)
                    .apply(lambda g: g.nlargest(5, "Drop"))
                    .reset_index(drop=True))
            sens = top5[["method", "label", "F1(0.0)", "F1(0.75)", "Drop"]]
            core_lines.append(f"**{key.capitalize()} — most cutoff-sensitive (F1(0) → F1(0.75) drop):**\n")
            core_lines.append(df_to_md_table(sens) + "\n")

        has_prec_rec = "precision_mean" in sub.columns and "recall_mean" in sub.columns
        if has_prec_rec and f1_0_col in pivot.columns:
            low_f1_labels = pivot.loc[pivot[f1_0_col] < 0.5, "label"].unique()
            if len(low_f1_labels) > 0:
                low_sub = sub[sub["label"].isin(low_f1_labels)].copy()
                grp_pr = (low_sub.groupby(["label", "method", "cutoff"])
                          [["f1_score_mean", "precision_mean", "recall_mean"]]
                          .mean().reset_index())
                grp_pr = grp_pr.sort_values(["label", "method", "cutoff"])
                for c in ["f1_score_mean", "precision_mean", "recall_mean"]:
                    grp_pr[c] = grp_pr[c].round(3)
                grp_pr = grp_pr.rename(columns={
                    "f1_score_mean": "F1", "precision_mean": "precision", "recall_mean": "recall"
                })
                # Full P/R-vs-cutoff goes to tables
                tbl_lines.append(f"**{key.capitalize()} low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**\n")
                tbl_lines.append(df_to_md_table(grp_pr) + "\n")
                # Compact list (label/method) goes to core
                pairs = grp_pr.groupby("label")["method"].apply(lambda s: ", ".join(sorted(set(s)))).reset_index()
                pairs.columns = ["label", "methods"]
                core_lines.append(f"**{key.capitalize()} — labels with F1 < 0.5 at cutoff=0:**\n")
                core_lines.append(df_to_md_table(pairs) + "\n")

    return "\n".join(core_lines), "\n".join(tbl_lines)


def section_cutoff_selection(base):
    """Per-key sweep of macro-averaged F1 / precision / recall across all
    cutoffs, with deltas vs cutoff=0 to surface the precision-vs-recall
    inflection point. Averaged over labels, references, and subsample_ref."""
    path = os.path.join(base, "cutoff_plots", "label_f1_plots", "label_cutoff_summary.tsv")
    df = load_optional(path)
    if df is None:
        return ""

    if not {"precision_mean", "recall_mean"}.issubset(df.columns):
        return ""

    chunks = []
    for key in KEY_ORDER:
        sub = df[df["key"] == key]
        if sub.empty:
            continue
        agg = (sub.groupby(["method", "cutoff"])
               [["f1_score_mean", "precision_mean", "recall_mean"]]
               .mean().reset_index())
        # Anchor at cutoff=0 per method for the deltas
        baselines = (agg[agg["cutoff"] == 0.0]
                     .set_index("method")[["precision_mean", "recall_mean"]])
        for c in ["f1_score_mean", "precision_mean", "recall_mean"]:
            agg[c] = agg[c].round(3)
        agg["ΔPrecision_vs_0"] = agg.apply(
            lambda r: round(r["precision_mean"] - baselines.loc[r["method"], "precision_mean"], 3)
            if r["method"] in baselines.index else float("nan"), axis=1)
        agg["ΔRecall_vs_0"] = agg.apply(
            lambda r: round(r["recall_mean"] - baselines.loc[r["method"], "recall_mean"], 3)
            if r["method"] in baselines.index else float("nan"), axis=1)
        agg = agg.sort_values(["method", "cutoff"])
        agg = agg.rename(columns={
            "f1_score_mean": "F1",
            "precision_mean": "precision",
            "recall_mean": "recall",
        })
        cols = ["method", "cutoff", "F1", "precision", "recall",
                "ΔPrecision_vs_0", "ΔRecall_vs_0"]
        chunks.append((key, agg[cols]))

    if not chunks:
        return ""

    out = []
    for key, tbl in chunks:
        out.append(f"**{key}**\n")
        out.append(df_to_md_table(tbl) + "\n")
    return "\n".join(out)


def _normalize_ref_name(name):
    """Strip non-alphanumeric chars and lowercase so that 'Dissection: Primary
    auditory cortex(A1)' (zero_support spelling) matches 'Dissection Primary
    auditory cortexA1' (label_cutoff_summary spelling)."""
    import re
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def section_reference_intersection_comparison(
    base, organism, pipeline, models_dir,
    cutoff=0.0, subsample_ref=500,
):
    """Per-key, per-method intersection-restricted reference comparison.

    Under the new pipeline, per-cell-type F1 is NaN where ref_support==0, so
    macro F1 EMMs across references are not directly comparable: each
    reference is graded on a different label set. This section recomputes a
    fair comparator from `label_cutoff_summary.tsv` by restricting to the
    intersection of labels across references.

    Output table per (method, key):
        reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable
    """
    if pipeline != "new":
        return ("_Not applicable — old pipeline used NaN → 0 for cell types "
                "absent from a reference, so per-reference macro F1 EMMs are "
                "directly comparable across references; no intersection "
                "restriction needed._\n")

    lcs_path = os.path.join(base, "cutoff_plots", "label_f1_plots",
                            "label_cutoff_summary.tsv")
    df = load_optional(lcs_path)
    if df is None:
        return ""

    # Reference EMMs (raw, for the macro_F1_emm column)
    ref_emm = (load_optional(os.path.join(models_dir,
                                          "reference_method_emmeans_summary.tsv"))
               if models_dir else None)

    # Coverage gaps from zero_support_celltypes.tsv
    if organism == "mus_musculus":
        cov_subdir = "tabulamuris-mus-musculus"
    else:
        cov_subdir = "ma-et-al-homo-sapiens" if pipeline == "new" else "no-ma-et-al-homo-sapiens"
    zs_path = os.path.join(PROJECT_DIR, "assets", "ref_coverage",
                           cov_subdir, "zero_support_celltypes.tsv")
    zs = load_optional(zs_path)
    zs_norm = None
    if zs is not None and {"level", "label", "dataset"}.issubset(zs.columns):
        zs = zs.copy()
        zs["dataset_norm"] = zs["dataset"].apply(_normalize_ref_name)
        zs_norm = zs

    # Filter label_cutoff_summary to the requested cutoff/subsample_ref
    sub = df[(df["cutoff"] == cutoff) & (df["subsample_ref"] == subsample_ref)].copy()
    if sub.empty:
        return ""
    sub["ref_norm"] = sub["reference"].apply(_normalize_ref_name)

    lines = [
        f"_Computed from `label_cutoff_summary.tsv` at cutoff={cutoff}, "
        f"subsample_ref={subsample_ref}. The new pipeline writes NaN F1 "
        f"where `ref_support == 0`, so per-reference macro F1 averages over "
        f"different label sets. `macro_F1_intersection` is the fair "
        f"comparator across references. `macro_F1_emm` is the raw model "
        f"estimate kept for context._\n"
    ]

    methods = sorted(sub["method"].unique())
    for key in KEY_ORDER:
        sub_k = sub[sub["key"] == key]
        if sub_k.empty:
            continue
        for method in methods:
            sub_km = sub_k[sub_k["method"] == method]
            if sub_km.empty:
                continue
            # Labels per reference
            labels_per_ref = (sub_km.groupby("reference")["label"]
                              .apply(lambda s: set(s.unique())).to_dict())
            if not labels_per_ref:
                continue
            intersection = set.intersection(*labels_per_ref.values())

            rows = []
            for ref, labels in labels_per_ref.items():
                ref_short = shorten_ref(ref)
                n_eval = len(labels)

                # Intersection-restricted mean
                if intersection:
                    mask = (sub_km["reference"] == ref) & (sub_km["label"].isin(intersection))
                    f1_intersection = sub_km.loc[mask, "f1_score_mean"].mean()
                else:
                    f1_intersection = float("nan")

                # Raw EMM
                if ref_emm is not None:
                    emm_match = ref_emm[
                        (ref_emm["reference"] == ref) & (ref_emm["key"] == key)
                        & (ref_emm["method"] == method)
                    ]
                    f1_emm = emm_match["response"].mean() if not emm_match.empty else float("nan")
                else:
                    f1_emm = float("nan")

                # Unannotatable count from zero_support
                if zs_norm is not None:
                    ref_n = _normalize_ref_name(ref)
                    n_unann = int(((zs_norm["level"] == key)
                                   & (zs_norm["dataset_norm"] == ref_n)).sum())
                else:
                    n_unann = ""

                rows.append({
                    "reference": ref_short,
                    "macro_F1_emm": round(f1_emm, 3) if pd.notna(f1_emm) else "—",
                    "n_labels_evaluated": n_eval,
                    "macro_F1_intersection": round(f1_intersection, 3) if pd.notna(f1_intersection) else "—",
                    "n_unannotatable": n_unann,
                })

            tbl = pd.DataFrame(rows).sort_values(
                "macro_F1_intersection",
                ascending=False,
                key=lambda s: s.where(s != "—", -1)
            )
            lines.append(f"**{key}, {method}** (intersection size: {len(intersection)})\n")
            lines.append(df_to_md_table(tbl) + "\n")

    return "\n".join(lines)


def section_hippocampal_contamination(base):
    contam_path = os.path.join(base, "aggregated_results", "files", "contamination.tsv")
    cutoff_path = os.path.join(base, "cutoff_plots", "label_f1_plots", "label_cutoff_summary.tsv")
    contam = load_optional(contam_path)
    cutoff_df = load_optional(cutoff_path)
    if contam is None:
        return "Hippocampal contamination analysis not available; old pipeline does not include ref_support=0 filtering.\n"

    hippo_labels = ["Hippocampal neuron", "DG", "CA1-ProS", "CA3"]
    mask = contam["label"].isin(hippo_labels)
    if "key" in contam.columns:
        mask = mask & (contam["key"] == "class")
    hippo = contam[mask]

    if hippo.empty:
        return "No hippocampal contamination detected.\n"

    spurious = (hippo.groupby(["cutoff", "method"])["predicted_support"]
                .mean().reset_index()
                .rename(columns={"predicted_support": "mean_spurious_per_query"}))
    spurious["mean_spurious_per_query"] = spurious["mean_spurious_per_query"].round(3)

    if cutoff_df is not None:
        cls = cutoff_df[cutoff_df["key"] == "class"]
        non_hippo_recall = (cls[~cls["label"].isin(hippo_labels)]
                            .groupby(["cutoff", "method"])["recall_mean"]
                            .mean().reset_index()
                            .rename(columns={"recall_mean": "mean_recall_non_hippo"}))
        non_hippo_recall["mean_recall_non_hippo"] = non_hippo_recall["mean_recall_non_hippo"].round(3)
        tbl = spurious.merge(non_hippo_recall, on=["cutoff", "method"], how="left")
    else:
        tbl = spurious

    tbl = tbl.sort_values(["method", "cutoff"])
    return df_to_md_table(tbl) + "\n"


def section_assay_exploration(base):
    path = os.path.join(base, "assay_exploration", "assay_model", "files",
                        "assay_emmeans_summary.tsv")
    df = load_optional(path)
    if df is None:
        return ""

    keys_present = [k for k in KEY_ORDER if k in df["key"].values]
    records = []
    for key in keys_present:
        sub = df[df["key"] == key]
        for _, r in sub.iterrows():
            records.append({
                "key": key,
                "ref_type": r["ref_type"],
                "query_type": r["query_type"],
                "EMM": f"{r['response']:.3f} [{r['asymp.LCL']:.3f}–{r['asymp.UCL']:.3f}]",
            })

    return df_to_md_table(pd.DataFrame(records)) + "\n"


# ---------------------------------------------------------------------------
# Per-dataset section
# ---------------------------------------------------------------------------

def dataset_section(name, base, pipeline=None):
    """Returns (core_md, tables_md). Core is the concise narrative summary;
    tables holds bulky raw tables for reference."""
    organism = detect_organism(base)
    formula  = find_model_formula(base)
    models_dir = find_models_dir(base)
    if pipeline is None:
        pipeline = detect_pipeline(base)

    pipeline_label = "new (scvi_rf + scvi_knn + seurat)" if pipeline == "new" else "old (scvi + seurat)"

    core = []
    tbls = []

    core.append(f"## {name}\n")
    core.append(f"**Organism:** {organism}  ")
    core.append(f"**Model formula:** `{formula}`  ")
    core.append(f"**Pipeline:** {pipeline_label}\n")

    cohort = section_study_cohort(base, organism)
    if cohort:
        core.append("### Study Cohort\n")
        core.append(cohort)

    mc = section_method_comparison(models_dir)
    if mc:
        core.append("### Method Performance (model-adjusted marginal means)\n")
        core.append(mc)

    contrasts = section_method_contrasts(models_dir)
    if contrasts:
        core.append("### Method Pairwise Contrasts\n")
        core.append(contrasts)

    cutoff = section_cutoff_sensitivity(models_dir)
    if cutoff:
        core.append("### Cutoff Sensitivity (method × cutoff EMMs)\n")
        core.append(cutoff)

    ref = section_reference_comparison(models_dir)
    if ref:
        core.append("### Reference × Method Performance\n")
        core.append(ref)

    intersect_tbl = section_reference_intersection_comparison(
        base, organism, pipeline, models_dir
    )
    if intersect_tbl:
        core.append("### Reference Coverage Trade-off (intersection-restricted)\n")
        core.append(intersect_tbl)

    sub = section_subsample_ref(models_dir)
    if sub:
        core.append("### Reference Subsample Size\n")
        core.append(sub)

    cov = section_covariates(models_dir)
    if cov:
        core.append("### Biological Covariates\n")
        core.append(cov)

    cutoff_sel = section_cutoff_selection(base)
    if cutoff_sel:
        core.append("### Cutoff Selection (full cutoff sweep)\n")
        core.append(cutoff_sel)

    label_core, label_tbls = section_label_cutoff_sensitivity(base)
    if label_core:
        core.append("### Per-Cell-Type Cutoff Sensitivity (summary)\n")
        core.append(label_core)
    if label_tbls:
        tbls.append("## Per-Cell-Type Cutoff Sensitivity (full tables)\n")
        tbls.append(label_tbls)

    # New STUDY_VARIANCE module writes here; old VARIANCE_SUMMARY had a
    # study_variance/study_variance/ subdir layout — fall back to that
    # so legacy main_branch outputs still resolve.
    sv_path = os.path.join(base, "study_variance", "study_variance_summary.tsv")
    if not os.path.exists(sv_path):
        legacy = os.path.join(base, "study_variance", "study_variance",
                              "study_variance_summary.tsv")
        if os.path.exists(legacy):
            sv_path = legacy
    sv_core, sv_tables = section_study_variance(sv_path, base=base)
    SV_NOT_AVAIL = ("_Not available — `study_variance/study_variance_summary.tsv` "
                    "not present. Re-run the pipeline with the STUDY_VARIANCE module enabled._\n")
    core.append("### Study Variance / Between-Study Heterogeneity\n")
    if sv_core:
        core.append(sv_core)
    else:
        core.append(SV_NOT_AVAIL)
    if sv_tables:
        tbls.append("## Study Variance — Full Hard-Label Tables\n")
        tbls.append(sv_tables)

    fm = section_label_failure_modes(base)
    if fm:
        core.append("### Failure Modes (cell-type-level, cutoff=0)\n")
        core.append(fm)

    mvl = section_macro_vs_label_conflict(base, models_dir)
    if mvl:
        core.append("### Macro F1 vs Per-Cell-Type Conflict\n")
        core.append(mvl)

    if organism == "mus_musculus":
        if pipeline == "new":
            contam = section_hippocampal_contamination(base)
            if contam:
                core.append("### Hippocampal Contamination\n")
                core.append(contam)
        else:
            core.append("### Hippocampal Contamination\n")
            core.append("_Not available — old pipeline does not write `contamination.tsv`. "
                        "Re-run on the new pipeline (knn branch) to obtain contamination estimates._\n")

    if organism == "mus_musculus":
        assay = section_assay_exploration(base)
        if assay:
            core.append("### Assay Exploration (mouse only)\n")
            core.append(assay)

    pareto_path = os.path.join(base, "config_pareto", "config_pareto_table.tsv")
    if not os.path.exists(pareto_path):
        # Fall back to old-pipeline location (main_branch results)
        legacy = os.path.join(base, "celltype_rankings", "config_pareto",
                              "config_pareto_table.tsv")
        if os.path.exists(legacy):
            pareto_path = legacy
    pareto_narr = section_pareto_narrative(pareto_path)
    if pareto_narr:
        core.append("### F1 vs Compute Trade-off (per taxonomy level)\n")
        core.append(pareto_narr)

    comptime_path = os.path.join(base, "comptime_plots", "comptime_summary.tsv")
    comptime = section_comptime(comptime_path)
    if comptime:
        core.append("### Computational Time\n")
        core.append(comptime)

    # ---- bulky tables routed to side file ----
    pareto_tbl = section_pareto(pareto_path)
    if pareto_tbl:
        tbls.append("## Pareto-Optimal Configurations (full table)\n")
        tbls.append(pareto_tbl)

    coverage = section_reference_coverage(organism, pipeline=pipeline)
    if coverage:
        tbls.append("## Reference Cell-Type Coverage\n")
        tbls.append(coverage)

    return "\n".join(core), "\n".join(tbls)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate reproducible results summary markdown (old pipeline)"
    )
    parser.add_argument("--base_dir", default=None,
                        help="Base directory containing dataset subdirectories "
                             "(globs for */100/dataset_id/SCT/gap_false)")
    parser.add_argument("--results_dir", default=None,
                        help="Path to a single dataset directory "
                             "(e.g. 2024-07-01/homo_sapiens_main_branch/100/dataset_id/SCT/gap_false). "
                             "Overrides --base_dir.")
    parser.add_argument("--outfile", default="summary.md",
                        help="Output markdown file path (concise summary).")
    parser.add_argument("--tables_outfile", default=None,
                        help="Optional output path for bulky raw tables. "
                             "Defaults to <outfile_dir>/summary_tables.md.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.results_dir:
        # Single-dataset mode: derive a display name from the path
        path = args.results_dir.rstrip("/")
        # Name = directory component right after the date prefix (e.g. homo_sapiens_main_branch)
        parts = path.split(os.sep)
        name = parts[-5] if len(parts) >= 5 else parts[0]
        datasets = [(name, path)]
    elif args.base_dir:
        datasets = discover_datasets(args.base_dir)
    else:
        datasets = discover_datasets("2024-07-01")

    if not datasets:
        src = args.results_dir or args.base_dir or "2024-07-01"
        print(f"No datasets found under {src}")
        return

    print(f"Found {len(datasets)} dataset(s): {[n for n, _ in datasets]}")

    # Detect pipeline from first dataset
    first_pipeline = detect_pipeline(datasets[0][1]) if datasets else "old"

    if first_pipeline == "old":
        title = "# Cell-Type Annotation Benchmarking: Results Summary (Old Pipeline)\n"
        warning = (
            "> WARNING: Old pipeline results (scVI monolithic + Seurat). No ref_support=0 filtering. "
            "Per-cell-type cutoff sensitivity tables unavailable. "
            "Compare with new pipeline results before drawing conclusions.\n"
        )
    else:
        title = "# Cell-Type Annotation Benchmarking: Results Summary\n"
        warning = ""

    tables_outfile = args.tables_outfile or os.path.join(
        os.path.dirname(args.outfile) or ".", "summary_tables.md"
    )

    core_lines = [
        title,
        warning,
        f"Generated from: `{args.results_dir or args.base_dir}/`\n",
        f"Bulky raw tables: see `{os.path.basename(tables_outfile)}`.\n",
        "---\n",
    ]
    table_lines = [
        "# Cell-Type Annotation Benchmarking: Raw Tables\n",
        f"Companion to `{os.path.basename(args.outfile)}`. Full per-cell-type "
        "matrices, Pareto configs, reference coverage, pairwise contrasts.\n",
        "---\n",
    ]

    for name, base in datasets:
        print(f"  Processing {name} ...")
        pipeline = detect_pipeline(base)
        core_md, tables_md = dataset_section(name, base, pipeline=pipeline)
        core_lines.append(core_md)
        core_lines.append("\n---\n")
        if tables_md:
            table_lines.append(f"# {name}\n")
            table_lines.append(tables_md)
            table_lines.append("\n---\n")

    os.makedirs(os.path.dirname(args.outfile) or ".", exist_ok=True)
    with open(args.outfile, "w") as fh:
        fh.write("\n".join(core_lines))
    print(f"Wrote {args.outfile}")

    if len(table_lines) > 3:
        os.makedirs(os.path.dirname(tables_outfile) or ".", exist_ok=True)
        with open(tables_outfile, "w") as fh:
            fh.write("\n".join(table_lines))
        print(f"Wrote {tables_outfile}")


if __name__ == "__main__":
    main()
