# bin/standalone

Hand-run scripts, not wired into any workflow.

- `pull_benchmarking_tables.py`: builds the method-, reference- and organism-level manuscript tables. Inputs: GLMM emmeans TSVs, study_variance_summary.tsv, label_cutoff_summary.tsv, contamination.tsv, assay_emmeans_summary.tsv under a run dir (paths set in `ORGANISM_BASES`). Output: `post-hoc-figures/benchmarking_tables/*.tsv`.

label_cutoff_summary.tsv is written by `bin/plot_cutoff.py` (module `plot_cutoff`), so no standalone regenerator is kept.
- `celltype_pr_cutoff_exploration.py`: per-cell-type precision vs recall at cutoff 0 and the F1 drop from cutoff 0 to 0.75. Inputs: label_cutoff_summary.tsv and study_variance_summary.tsv per organism (paths in `ORGANISMS`, currently stale). Outputs: `post-hoc-figures/celltype_precision_recall/` (cited by sc-manuscript propositions doc).
- `plot_study_variance_combined.py`: per-cell-type F1 by study (strip + box), Human and Mouse. Writes `study_variance_combined*.png` (poster reads the `_hs_class_mm_family` pair under `combined_orgs/main_branch`, frozen). Default inputs still point at deleted `*_main_branch` runs, so pass `--hs_label_results` and `--mm_label_results`.

The combined figures script is `bin/plot_combined_figures.R` (moved out of this directory; it is now the single source and is also called by the `PLOT_PUB_FIGURES` module). Two-organism mode (hand-run from the repo root): `Rscript bin/plot_combined_figures.R --outdir combined_orgs/knn` writes `combined_figure_panel_*.png` and `combined_figure_legend.png`; defaults read `homo_sapiens_three_classifier/100` and `mus_musculus_census_map_fixes/100`. Single-organism mode (`--organism homo_sapiens|mus_musculus` plus explicit files) writes only `<prefix>_combined.png`.
