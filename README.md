# cell_annotation_summary.nf

This repository is published on GitHub as `rachadele/cell_annotation_summary.nf`. Our local checkout is named `evaluation_summary.nf`, and some file paths, comments and run names use that name.

## Purpose

We wrote this Nextflow (DSL2) pipeline to summarize the cell type annotation benchmark. It reads the per-cutoff scores written by annotation-benchmark (formerly nextflow_eval_pipeline), joins run parameters, aggregates macro F1 per sample and per cell type, and fits ordered beta GLMMs (glmmTMB, emmeans) comparing scVI RF, scVI kNN and Seurat across human and mouse brain studies. `docs/pipeline.md` describes the modules, parameters and models; `docs/usage.md` and `bin/standalone/README.md` describe the hand-run scripts.

## Manuscript outputs

Figure 2 was drawn by `bin/plot_combined_figures.R` from the pipeline's aggregated model outputs:

```bash
nextflow run main.nf -params-file params/params.hs.json   # and params/params.mm.json
Rscript bin/plot_combined_figures.R --outdir combined_orgs/cmc_only_treatment_fix --composite --print
```

Tables S1 to S4 were written by `bin/standalone/make_supplement_tables.py`, which `scripts/make_tables.sh` in sc-manuscript calls. The ordered beta estimates and contrasts quoted in the Results came from the `aggregated_models` step of `main.nf`. Tag `v1.0.0` holds the code used for the manuscript; the recorded producer commits differed from it only in path handling.

## Paths

Locations outside the repository are set in `config/paths.env` (WORKSPACE, NF_RESULTS, CONDA_ENVS, EVALSUM_WORK_ROOT). An environment variable with the same name overrides the file. Python scripts read it through `bin/paths_config.py`, R scripts through `bin/paths_config.R` and shell scripts through `config/load_paths.sh`. The files in `params/` keep the absolute input paths of the original runs; edit them, or pass `--results` and `--mapping_file`, to run elsewhere.

## Software

R 4.3 environments are defined in `envs/r-manuscript.yml` (exact versions in `envs/r-manuscript.lock.txt`) and the Python environment in `envs/scanpyenv.yml`. The configs name the R environment `r4.3` under `CONDA_ENVS`.

## Data

Result tables and figures are not tracked in git; they are deposited on Zenodo. Sample metadata (disease, sex, age and other per-donor fields) are not included in this repository or its results. Fetch them by following METADATA.md at METADATA.md in the Zenodo data record (https://doi.org/10.5281/zenodo.25254640).

## Related repositories

The annotation pipeline itself is a separate repository, PavlidisLab/sc-annotation-pipeline (Apache-2.0, release v2.2.0).

## License and citation

We released this code under the MIT License (`LICENSE`). Cite it with `CITATION.cff`.

## Citation
Each GitHub release of this repository is archived on Zenodo with a DOI (see the Zenodo badge or search Zenodo for the repository name); cite the release you used and the manuscript "Large-scale reference-guided cell type re-annotation of single-cell brain data" (Schwartz, Poirier-Morency and Pavlidis). The tables behind the figures and the sample metadata are in the Zenodo data record https://doi.org/10.5281/zenodo.25254640.
