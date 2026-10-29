# bin/standalone

Hand-run scripts, not wired into any workflow.

- `pull_benchmarking_tables.py`: builds the method-, reference- and organism-level manuscript tables. Inputs: GLMM emmeans TSVs, study_variance_summary.tsv, label_cutoff_summary.tsv, contamination.tsv, assay_emmeans_summary.tsv under a run dir (paths set in `ORGANISM_BASES`). Output: `post-hoc-figures/benchmarking_tables/*.tsv`.

label_cutoff_summary.tsv is written by `bin/plot_cutoff.py` (module `plot_cutoff`), so no standalone regenerator is kept.
- `plot_celltype_figure.R`: manuscript Figure 3. Per-cell-type F1 by study (human and mouse heatmaps, three classifiers) and F1 against query support at each organism's production setting, with Spearman rho for support and reference support. Inputs: `--hs_dir`/`--mm_dir` run dirs (reads `aggregated_results/files/label_results.tsv.gz`). Outputs: `celltype_figure.png`, TSVs and a manifest in `--outdir` (current: `combined_orgs/cmc_only_treatment_fix`). Replaces `benchmark-post-hoc/final_study_correlation/celltype_by_study.py` for the manuscript.
- `plot_comptime_combined.py`: manuscript Figure S3. Human and mouse runtime and peak memory from the two `comptime_plots/comptime_summary.tsv` tables written by `bin/plot_comptime.py` (module `PLOT_COMPTIME`). Outputs: `--out` PNG, `<out>_per_sample.tsv` and a manifest.
- `plot_study_variance_combined.py`: per-cell-type F1 by study (strip + box), Human and Mouse. Writes `study_variance_combined*.png` (poster reads the `_hs_class_mm_family` pair under `combined_orgs/main_branch`, frozen). Default inputs still point at deleted `*_main_branch` runs, so pass `--hs_label_results` and `--mm_label_results`.

The combined figures script is `bin/plot_combined_figures.R` (no workflow step calls it since `PLOT_PUB_FIGURES` was removed). Two-organism mode (hand-run from the repo root): `Rscript bin/plot_combined_figures.R --outdir combined_orgs/knn` writes `combined_figure_panel_*.png` and `combined_figure_legend.png`; defaults read `homo_sapiens_three_classifier/100` and `mus_musculus_census_map_fixes/100`. Add `--composite --print` to also write one print-size (183 mm, text at least 10 pt) `<prefix>_combined.png` for manuscript Figure 2 (current: `combined_orgs/cmc_only_treatment_fix`). Single-organism mode (`--organism homo_sapiens|mus_musculus` plus explicit files) writes only `<prefix>_combined.png`.
