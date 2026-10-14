# Findings: model behavior

## Cutoff term

We fit cutoff as a straight line at first. In mouse (subclass, cutoff 0, ref 100), raw F1 is flat from cutoff 0 to about 0.25 (RF to about 0.1) and then falls, so the line inflated the cutoff-0 estimates, most for RF. Fitting cutoff as a factor changed the modeled means from RF 0.892, kNN 0.887, Seurat 0.860 to kNN 0.875, Seurat 0.852, RF 0.846, and lowered AIC from −35,274 to −36,618. The full mouse pipeline ran without errors and produced the same set of tables. Human ranking did not flip under the linear term; RF was inflated by about 0.04.

## Reference size

`subsample_ref` enters the model as one effect shared by all methods, with no `method:subsample_ref` term. Estimates are reported at ref 100, but the model is fit on every row, so ref 50 and ref 500 rows still shape each method's estimate. In mouse, Seurat's study-level F1 at cutoff 0 is 0.876 at ref 100, 0.854 at ref 500 and 0.757 at ref 50, while kNN stays near 0.85. That drop pulled Seurat's estimate down. Refitting without ref 50 rows gave Seurat 0.867, kNN 0.866 and RF 0.836, close to the raw order (Seurat 0.876, kNN 0.851, RF 0.814). A `method:subsample_ref` term or dropping ref 50 is not yet in the pipeline.

## Study-level and sample-level aggregates conflict

The two ways of averaging macro F1 give different method orders, and this is a major source of confusion in the audit. Study level averages samples within a study, then studies; sample level averages samples directly, so studies with many samples dominate (two mouse studies hold 37 of 65 samples). For the whole cortex reference at cutoff 0, ref 100, subclass, human was RF 0.893, Seurat 0.879, kNN 0.848 at sample level but RF 0.853, Seurat 0.849, kNN 0.824 at study level (RF and Seurat tied). Mouse was kNN 0.813, Seurat 0.809, RF 0.740 at sample level but Seurat 0.854, kNN 0.836, RF 0.782 at study level. The top human config was Seurat (study) or RF (sample). Sample-level intervals treat samples as independent and are too narrow. Always state the unit when quoting an F1 or a ranking.

## Study random effect

Removing `(1 | study)` lowered every method by about 0.017 (RF 0.828, kNN 0.858, Seurat 0.834) and did not change the order. Without it, intervals were about ten times narrower, which treats samples as independent.

## Standard errors

The human emmeans had NA standard errors in every snapshot since 2026-09-17, because glmmTMB hit its default iteration limit (non-positive-definite Hessian). With `iter.max = eval.max = 2000`, all 60 coefficients had finite SEs (about 25 minutes on the subclass key).

## Sources

Scripts and outputs are in `benchmark-tracking/celltype_audit/model_fit_check/` (`mouse_cutoff_factor.R`, `mouse_no_study_term.R`, `mouse_no_ref50.R`, `why_rank3.py`). Study and sample level config rankings are in `benchmark-tracking/celltype_audit/figures/config_ranking/` (`*_study.png`, `*_sample.png`); the whole cortex numbers come from the same `sample_results.tsv.gz` at cutoff 0, ref 100.
