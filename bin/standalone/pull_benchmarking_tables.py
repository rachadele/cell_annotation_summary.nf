#!/usr/bin/env python3
"""Pull method-/reference-/organism-level manuscript tables straight from raw
pipeline artifacts (GLMM emmeans TSVs, study_variance_summary.tsv,
label_cutoff_summary.tsv, config_pareto_table.tsv, contamination.tsv,
assay_emmeans_summary.tsv), bypassing the deleted summary.md snapshot.

Complements bin/standalone/celltype_pr_cutoff_exploration.py, which covers the
per-cell-type precision/recall + cutoff-sensitivity side. This script covers
method-level, reference-level, and organism-level tables — no per-cell-type
duplication with that script.

No invented thresholds: where the deleted generate_results_summary.py applied
an arbitrary cutoff (e.g. study-variance "mean_f1 < 0.75 or std_f1 > 0.20"
flagging), this script reports the full ranked table instead of filtering to
a hand-picked category.
"""

import argparse
import glob
import os
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

KEY_ORDER = ["global", "family", "class", "subclass"]

BASE = "/space/grp/rschwartz/rschwartz/evaluation_summary.nf-worktrees/integrate-scvi-knn"

ORGANISM_BASES = {
    "mus_musculus": f"{BASE}/2024-07-01/mus_musculus_three_classifier/100/dataset_id/SCT/gap_false",
    "homo_sapiens": f"{BASE}/2024-07-01/homo_sapiens_three_classifier/50/dataset_id/SCT/gap_false",
}

COVARIATE_FILES = ["treatment", "sex", "disease_state", "region_match"]
HIPPO_LABELS = ["Hippocampal neuron", "DG", "CA1-ProS", "CA3"]


def clean(df):
    """R writes quoted headers/values in some emmeans outputs; strip them."""
    df = df.rename(columns=lambda c: str(c).strip('"'))
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip('"') if hasattr(df[c], "str") else df[c]
    return df


def find_models_dir(base):
    matches = glob.glob(os.path.join(base, "aggregated_models", "*", "files"))
    return matches[0] if matches else None


def read_optional(path):
    if path and os.path.exists(path):
        return clean(pd.read_csv(path, sep="\t"))
    return None


def newest(paths):
    """Given candidate paths for the same logical file, return the one with
    the newest mtime (works around a self-nested publishDir bug that leaves
    a stale copy alongside a regenerated one for config_pareto_table.tsv)."""
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return None
    return max(existing, key=os.path.getmtime)


# ---------------------------------------------------------------------------
# Table builders — each returns a DataFrame with 'organism' as first column
# ---------------------------------------------------------------------------

def table_study_cohort(organism, base):
    path = os.path.join(base, "aggregated_results", "files", "study_factor_summary.tsv.gz")
    df = read_optional(path)
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_method_performance(organism, models_dir):
    df = read_optional(os.path.join(models_dir, "method_emmeans_summary.tsv")) if models_dir else None
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_method_contrasts(organism, models_dir):
    df = read_optional(os.path.join(models_dir, "method_emmeans_estimates.tsv")) if models_dir else None
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_cutoff_sensitivity_method(organism, models_dir):
    df = read_optional(os.path.join(models_dir, "method_cutoff_effects.tsv")) if models_dir else None
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_reference_method(organism, models_dir):
    df = read_optional(os.path.join(models_dir, "reference_method_emmeans_summary.tsv")) if models_dir else None
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_subsample_ref(organism, models_dir):
    df = read_optional(os.path.join(models_dir, "subsample_ref_emmeans_summary.tsv")) if models_dir else None
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_covariates(organism, models_dir):
    frames = []
    for cov in COVARIATE_FILES:
        df = read_optional(os.path.join(models_dir, f"{cov}_emmeans_summary.tsv")) if models_dir else None
        if df is None:
            continue
        df = df.copy()
        df.insert(0, "covariate", cov)
        frames.append(df)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "organism", organism)
    return out


def table_reference_intersection(organism, lcs):
    sub_all = lcs[(lcs["cutoff"] == 0.0) & (lcs["subsample_ref"] == 500)]
    rows = []
    for key in KEY_ORDER:
        sub_k = sub_all[sub_all["key"] == key]
        for method in sorted(sub_k["method"].unique()):
            sub = sub_k[sub_k["method"] == method]
            labels_per_ref = sub.groupby("reference")["label"].apply(lambda s: set(s.unique())).to_dict()
            if not labels_per_ref:
                continue
            intersection = set.intersection(*labels_per_ref.values())
            for ref, labels in labels_per_ref.items():
                if intersection:
                    mask = (sub["reference"] == ref) & (sub["label"].isin(intersection))
                    f1_intersection = sub.loc[mask, "f1_score_mean"].mean()
                else:
                    f1_intersection = float("nan")
                rows.append({
                    "organism": organism, "key": key, "method": method, "reference": ref,
                    "n_labels_evaluated": len(labels),
                    "macro_F1_intersection": f1_intersection,
                    "intersection_size": len(intersection),
                })
    if not rows:
        return None
    return pd.DataFrame(rows).sort_values(["key", "method", "macro_F1_intersection"], ascending=[True, True, False])


def table_study_variance(organism, base):
    path = os.path.join(base, "study_variance", "study_variance", "study_variance_summary.tsv")
    df = read_optional(path)
    if df is None:
        return None
    df = df[df["cutoff"] == 0.0].copy()
    df.insert(0, "organism", organism)
    df["rank_worst_f1"] = df.groupby("key")["mean_f1"].rank(ascending=True, method="first").astype(int)
    df["rank_highest_std"] = df.groupby("key")["std_f1"].rank(ascending=False, method="first").astype(int)
    return df.sort_values(["key", "mean_f1"])


def table_hippocampal_contamination(organism, base):
    if organism != "mus_musculus":
        return None
    contam_path = os.path.join(base, "aggregated_results", "files", "contamination.tsv")
    lcs_path = os.path.join(base, "cutoff_plots", "label_f1_plots", "label_cutoff_summary.tsv")
    contam = read_optional(contam_path)
    lcs = read_optional(lcs_path)
    if contam is None:
        return None
    mask = contam["label"].isin(HIPPO_LABELS) & (contam["key"] == "class")
    hippo = contam[mask]
    if hippo.empty:
        return None
    spurious = (hippo.groupby(["cutoff", "method"])["predicted_support"].mean()
                .reset_index().rename(columns={"predicted_support": "mean_spurious_per_query"}))
    if lcs is not None:
        cls = lcs[lcs["key"] == "class"]
        non_hippo = (cls[~cls["label"].isin(HIPPO_LABELS)].groupby(["cutoff", "method"])["recall_mean"].mean()
                     .reset_index().rename(columns={"recall_mean": "mean_recall_non_hippo"}))
        tbl = spurious.merge(non_hippo, on=["cutoff", "method"], how="left")
    else:
        tbl = spurious
    tbl.insert(0, "organism", organism)
    return tbl.sort_values(["method", "cutoff"])


def table_assay_exploration(organism, base):
    if organism != "mus_musculus":
        return None
    path = os.path.join(base, "assay_exploration", "assay_model", "files", "assay_emmeans_summary.tsv")
    df = read_optional(path)
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_computational_time(organism, base):
    path = os.path.join(base, "comptime_plots", "comptime_summary.tsv")
    df = read_optional(path)
    if df is None:
        return None
    df = df.copy()
    df.insert(0, "organism", organism)
    return df


def table_pareto(organism, base):
    path = newest([
        os.path.join(base, "config_pareto", "config_pareto_table.tsv"),
        os.path.join(base, "config_pareto", "config_pareto", "config_pareto_table.tsv"),
    ])
    df = read_optional(path)
    if df is None:
        return None, None
    df = df.copy()
    df.insert(0, "organism", organism)
    pareto = df[df["pareto"] == True].copy() if "pareto" in df.columns else df

    narrative_rows = []
    for key in KEY_ORDER:
        sub = pareto[pareto["key"] == key]
        if sub.empty:
            continue
        cheapest = sub.loc[sub["total_duration_hrs"].idxmin()]
        best = sub.loc[sub["mean_f1"].idxmax()]
        narrative_rows.append({
            "organism": organism, "key": key, "n_pareto_configs": len(sub),
            "f1_min": sub["mean_f1"].min(), "f1_max": sub["mean_f1"].max(),
            "hours_min": sub["total_duration_hrs"].min(), "hours_max": sub["total_duration_hrs"].max(),
            "cheapest_method": cheapest.get("method_display", cheapest.get("method")),
            "cheapest_reference": cheapest.get("ref_short", cheapest.get("reference")),
            "cheapest_subsample_ref": cheapest["subsample_ref"],
            "cheapest_f1": cheapest["mean_f1"], "cheapest_hours": cheapest["total_duration_hrs"],
            "best_f1_method": best.get("method_display", best.get("method")),
            "best_f1_reference": best.get("ref_short", best.get("reference")),
            "best_f1_subsample_ref": best["subsample_ref"],
            "best_f1": best["mean_f1"], "best_f1_hours": best["total_duration_hrs"],
        })
    narrative = pd.DataFrame(narrative_rows) if narrative_rows else None
    return pareto, narrative


# ---------------------------------------------------------------------------
# Validation against known-correct numbers from the (now-deleted) summary.md
# ---------------------------------------------------------------------------

def run_validations(results):
    checks = []

    mp = results["method_performance"]
    if mp is not None:
        for organism, key, exp in [
            ("homo_sapiens", "subclass", {"seurat": 0.867, "scvi_rf": 0.892, "scvi_knn": 0.847}),
            ("mus_musculus", "subclass", {"seurat": 0.809, "scvi_rf": 0.804, "scvi_knn": 0.795}),
        ]:
            sub = mp[(mp.organism == organism) & (mp.key == key)]
            for method, val in exp.items():
                row = sub[sub.method == method]
                ok = not row.empty and abs(row["response"].iloc[0] - val) < 0.001
                checks.append((f"{organism} method_performance {key} {method}", ok,
                               f"expected {val}, got {row['response'].iloc[0] if not row.empty else 'MISSING'}"))

    mc = results["method_contrasts"]
    if mc is not None:
        sub = mc[(mc.organism == "homo_sapiens") & (mc.key == "global") & (mc.contrast.str.contains("scvi_rf"))]
        sub = sub[sub.contrast.str.contains("seurat")]
        ok = not sub.empty and abs(sub["odds.ratio"].iloc[0] - 0.671) < 0.001
        checks.append(("homo_sapiens method_contrasts global seurat/scvi_rf", ok,
                        f"expected 0.671, got {sub['odds.ratio'].iloc[0] if not sub.empty else 'MISSING'}"))

    sr = results["subsample_ref"]
    if sr is not None:
        sub = sr[(sr.organism == "mus_musculus") & (sr.key == "global") & (sr.subsample_ref == 500)]
        ok = not sub.empty and abs(sub["response"].iloc[0] - 0.931) < 0.001
        checks.append(("mus_musculus subsample_ref global ss=500", ok,
                        f"expected 0.931, got {sub['response'].iloc[0] if not sub.empty else 'MISSING'}"))

    checks.append(("homo_sapiens computational_time scVI Query Processing ss=100", False,
                    "SKIPPED — see report: no comptime data exists for *_three_classifier runs "
                    "(only *_main_branch has comptime_summary.tsv committed); the given validation "
                    "number does not match main_branch either, and its closest match "
                    "(mean_memory=1.858) comes from homo_sapiens_ma_et_al, a different variant."))

    hc = results["hippo_contamination"]
    if hc is not None:
        sub = hc[(hc.organism == "mus_musculus") & (hc.cutoff == 0.0) & (hc.method == "seurat")]
        ok = (not sub.empty and abs(sub["mean_spurious_per_query"].iloc[0] - 1.667) < 0.001
              and abs(sub["mean_recall_non_hippo"].iloc[0] - 0.655) < 0.001)
        checks.append(("mus_musculus hippocampal_contamination cutoff=0 seurat", ok,
                        f"got spurious={sub['mean_spurious_per_query'].iloc[0] if not sub.empty else 'MISSING'}, "
                        f"recall_non_hippo={sub['mean_recall_non_hippo'].iloc[0] if not sub.empty else 'MISSING'}"))

    ae = results["assay_exploration"]
    if ae is not None:
        sub = ae[(ae.organism == "mus_musculus") & (ae.key == "global")
                 & (ae.ref_type == "cell_only") & (ae.query_type == "single-cell")]
        ok = not sub.empty and abs(sub["response"].iloc[0] - 0.794) < 0.001
        checks.append(("mus_musculus assay_exploration global cell_only/single-cell", ok,
                        f"expected 0.794, got {sub['response'].iloc[0] if not sub.empty else 'MISSING'}"))

    pn = results["pareto_narrative"]
    if pn is not None:
        sub = pn[(pn.organism == "homo_sapiens") & (pn.key == "global")]
        ok = (not sub.empty and sub["n_pareto_configs"].iloc[0] == 23
              and abs(sub["f1_min"].iloc[0] - 0.906) < 0.001 and abs(sub["f1_max"].iloc[0] - 0.990) < 0.001)
        checks.append(("homo_sapiens pareto_narrative global", ok,
                        f"got n={sub['n_pareto_configs'].iloc[0] if not sub.empty else 'MISSING'}, "
                        f"f1_range=[{sub['f1_min'].iloc[0] if not sub.empty else '?'}, "
                        f"{sub['f1_max'].iloc[0] if not sub.empty else '?'}]"))

    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=f"{BASE}/post-hoc-figures/benchmarking_tables")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    outputs = {
        "study_cohort": [], "method_performance": [], "method_contrasts": [],
        "cutoff_sensitivity_method": [], "reference_method": [], "subsample_ref": [],
        "covariates": [], "reference_intersection": [], "study_variance": [],
        "hippo_contamination": [], "assay_exploration": [], "computational_time": [],
        "pareto": [], "pareto_narrative": [],
    }

    for organism, base in ORGANISM_BASES.items():
        models_dir = find_models_dir(base)
        lcs_path = os.path.join(base, "cutoff_plots", "label_f1_plots", "label_cutoff_summary.tsv")
        lcs = read_optional(lcs_path)  # loaded once, reused for reference_intersection

        outputs["study_cohort"].append(table_study_cohort(organism, base))
        outputs["method_performance"].append(table_method_performance(organism, models_dir))
        outputs["method_contrasts"].append(table_method_contrasts(organism, models_dir))
        outputs["cutoff_sensitivity_method"].append(table_cutoff_sensitivity_method(organism, models_dir))
        outputs["reference_method"].append(table_reference_method(organism, models_dir))
        outputs["subsample_ref"].append(table_subsample_ref(organism, models_dir))
        outputs["covariates"].append(table_covariates(organism, models_dir))
        outputs["reference_intersection"].append(
            table_reference_intersection(organism, lcs) if lcs is not None else None)
        outputs["study_variance"].append(table_study_variance(organism, base))
        outputs["hippo_contamination"].append(table_hippocampal_contamination(organism, base))
        outputs["assay_exploration"].append(table_assay_exploration(organism, base))
        outputs["computational_time"].append(table_computational_time(organism, base))
        pareto, narrative = table_pareto(organism, base)
        outputs["pareto"].append(pareto)
        outputs["pareto_narrative"].append(narrative)

    results = {}
    for name, frames in outputs.items():
        frames = [f for f in frames if f is not None]
        combined = pd.concat(frames, ignore_index=True) if frames else None
        results[name] = combined
        if combined is not None:
            path = os.path.join(args.outdir, f"{name}.tsv")
            combined.to_csv(path, sep="\t", index=False)
            print(f"wrote {path} ({len(combined)} rows)")
        else:
            print(f"SKIPPED {name}: no source data found for any organism")

    print("\n=== validation against known-correct numbers ===")
    checks = run_validations(results)
    n_pass = sum(1 for _, ok, _ in checks if ok)
    for label, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label} — {detail}")
    print(f"\n{n_pass}/{len(checks)} checks passed")


if __name__ == "__main__":
    main()
