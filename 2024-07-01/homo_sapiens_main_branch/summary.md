# Cell-Type Annotation Benchmarking: Results Summary (Old Pipeline)

> WARNING: Old pipeline results (scVI monolithic + Seurat). No ref_support=0 filtering. Per-cell-type cutoff sensitivity tables unavailable. Compare with new pipeline results before drawing conclusions.

Generated from: `/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2024-07-01/homo_sapiens_main_branch/100/dataset_id/SCT/gap_false/`

> *AI-generated report — 2026-05-08*

Bulky raw tables: see `summary_tables.md`.

---

## homo_sapiens_main_branch

**Organism:** homo_sapiens  
**Model formula:** `macro f1 ~ reference + method + cutoff + subsample ref + disease state + sex + method:cutoff + reference:method`  
**Pipeline:** old (scvi + seurat)

### Study Cohort

| study | disease | sex | Region | Samples | Cells | Subclasses |
| --- | --- | --- | --- | --- | --- | --- |
| CMC | control | nan | nan | 100 | 10000 | 21 |
| DevBrain | control | nan | nan | 16 | 1600 | 21 |
| GSE180670 | control | nan | nan | 4 | 400 | 2 |
| GSE237718 | control | nan | nan | 56 | 5600 | 7 |
| Ling-2024 | Affected, Unaffected | male, female | nan | 191 | 19100 | 16 |
| MultiomeBrain | control | nan | nan | 21 | 2061 | 21 |
| PTSDBrainomics | control | nan | nan | 19 | 1900 | 21 |
| SZBDMulti-Seq | control | nan | nan | 72 | 7194 | 21 |
| UCLA-ASD | control | nan | nan | 51 | 5100 | 21 |

### Method Performance (model-adjusted marginal means)

| key | seurat | scvi |
| --- | --- | --- |
| global | 0.976 [0.971–0.980] | 0.989 [0.987–0.991] |
| family | 0.950 [0.942–0.956] | 0.973 [0.968–0.976] |
| class | 0.931 [0.906–0.949] | 0.950 [0.932–0.964] |
| subclass | 0.900 [0.860–0.930] | 0.929 [0.898–0.950] |

### Method Pairwise Contrasts

| key | contrast | odds.ratio | p.value |
| --- | --- | --- | --- |
| global | seurat / scvi | 0.45 | < 1e-300 |
| family | seurat / scvi | 0.532 | < 1e-300 |
| class | seurat / scvi | 0.709 | < 1e-289 |
| subclass | seurat / scvi | 0.696 | < 1e-300 |

### Cutoff Sensitivity (method × cutoff EMMs)

| key | cutoff | scvi | seurat |
| --- | --- | --- | --- |
| global | 0.0 | 0.983 | 0.976 |
| global | 0.05 | 0.979 | 0.974 |
| global | 0.1 | 0.973 | 0.972 |
| global | 0.15 | 0.965 | 0.97 |
| global | 0.2 | 0.956 | 0.968 |
| global | 0.25 | 0.944 | 0.966 |
| global | 0.5 | 0.827 | 0.951 |
| global | 0.75 | 0.577 | 0.931 |
| family | 0.0 | 0.961 | 0.95 |
| family | 0.05 | 0.953 | 0.947 |
| family | 0.1 | 0.944 | 0.943 |
| family | 0.15 | 0.934 | 0.94 |
| family | 0.2 | 0.921 | 0.936 |
| family | 0.25 | 0.907 | 0.933 |
| family | 0.5 | 0.794 | 0.91 |
| family | 0.75 | 0.606 | 0.881 |
| class | 0.0 | 0.934 | 0.914 |
| class | 0.05 | 0.925 | 0.911 |
| class | 0.1 | 0.916 | 0.909 |
| class | 0.15 | 0.905 | 0.906 |
| class | 0.2 | 0.892 | 0.903 |
| class | 0.25 | 0.879 | 0.9 |
| class | 0.5 | 0.787 | 0.883 |
| class | 0.75 | 0.654 | 0.863 |
| subclass | 0.0 | 0.909 | 0.885 |
| subclass | 0.05 | 0.898 | 0.882 |
| subclass | 0.1 | 0.886 | 0.879 |
| subclass | 0.15 | 0.873 | 0.875 |
| subclass | 0.2 | 0.859 | 0.872 |
| subclass | 0.25 | 0.844 | 0.868 |
| subclass | 0.5 | 0.745 | 0.849 |
| subclass | 0.75 | 0.613 | 0.827 |

### Reference × Method Performance

| key | ref_short | scvi | seurat |
| --- | --- | --- | --- |
| global | Dissection A1 | 0.984 | 0.978 |
| global | Dissection ACC | 0.982 | 0.977 |
| global | Dissection AnG | 0.985 | 0.978 |
| global | Dissection DFC | 0.966 | 0.955 |
| global | Dissection S1 | 0.985 | 0.977 |
| global | Dissection V1 | 0.979 | 0.979 |
| global | Human MC SMART-seq | 0.964 | 0.964 |
| global | SEA-AD DLPFC | 0.988 | 0.979 |
| global | SEA-AD MTG | 0.988 | 0.977 |
| global | Whole cortex | 0.989 | 0.976 |
| family | Dissection A1 | 0.959 | 0.955 |
| family | Dissection ACC | 0.963 | 0.953 |
| family | Dissection AnG | 0.962 | 0.955 |
| family | Dissection DFC | 0.904 | 0.816 |
| family | Dissection S1 | 0.964 | 0.953 |
| family | Dissection V1 | 0.956 | 0.958 |
| family | Human MC SMART-seq | 0.927 | 0.947 |
| family | SEA-AD DLPFC | 0.971 | 0.958 |
| family | SEA-AD MTG | 0.969 | 0.955 |
| family | Whole cortex | 0.973 | 0.95 |
| class | Dissection A1 | 0.941 | 0.926 |
| class | Dissection ACC | 0.944 | 0.928 |
| class | Dissection AnG | 0.945 | 0.93 |
| class | Dissection DFC | 0.909 | 0.864 |
| class | Dissection S1 | 0.944 | 0.926 |
| class | Dissection V1 | 0.932 | 0.932 |
| class | Human MC SMART-seq | 0.86 | 0.822 |
| class | SEA-AD DLPFC | 0.951 | 0.934 |
| class | SEA-AD MTG | 0.951 | 0.93 |
| class | Whole cortex | 0.95 | 0.931 |
| subclass | Dissection A1 | 0.913 | 0.895 |
| subclass | Dissection ACC | 0.918 | 0.899 |
| subclass | Dissection AnG | 0.919 | 0.902 |
| subclass | Dissection DFC | 0.872 | 0.824 |
| subclass | Dissection S1 | 0.914 | 0.892 |
| subclass | Dissection V1 | 0.91 | 0.895 |
| subclass | Human MC SMART-seq | 0.852 | 0.842 |
| subclass | SEA-AD DLPFC | 0.931 | 0.907 |
| subclass | SEA-AD MTG | 0.926 | 0.903 |
| subclass | Whole cortex | 0.929 | 0.9 |

### Reference Coverage Trade-off (intersection-restricted)

_Not applicable — old pipeline used NaN → 0 for cell types absent from a reference, so per-reference macro F1 EMMs are directly comparable across references; no intersection restriction needed._

### Reference Subsample Size

| key | subsample_ref | EMM |
| --- | --- | --- |
| global | 500 | 0.984 [0.980–0.986] |
| global | 100 | 0.986 [0.984–0.989] |
| global | 50 | 0.983 [0.979–0.986] |
| family | 500 | 0.963 [0.957–0.968] |
| family | 100 | 0.968 [0.963–0.972] |
| family | 50 | 0.964 [0.958–0.968] |
| class | 500 | 0.941 [0.920–0.957] |
| class | 100 | 0.943 [0.922–0.958] |
| class | 50 | 0.933 [0.909–0.951] |
| subclass | 500 | 0.916 [0.880–0.941] |
| subclass | 100 | 0.918 [0.883–0.943] |
| subclass | 50 | 0.907 [0.868–0.935] |

### Biological Covariates

**sex**

| key | sex | EMM |
| --- | --- | --- |
| global | female | 0.983 [0.979–0.986] |
| global | male | 0.984 [0.981–0.987] |
| family | female | 0.962 [0.957–0.967] |
| family | male | 0.963 [0.957–0.968] |
| class | female | 0.941 [0.920–0.957] |
| class | male | 0.941 [0.920–0.957] |
| subclass | female | 0.915 [0.879–0.941] |
| subclass | male | 0.916 [0.881–0.942] |

**disease_state**

| key | disease_state | EMM |
| --- | --- | --- |
| global | control | 0.982 [0.979–0.985] |
| global | disease | 0.985 [0.981–0.987] |
| family | control | 0.962 [0.956–0.967] |
| family | disease | 0.964 [0.958–0.968] |
| class | control | 0.937 [0.915–0.954] |
| class | disease | 0.945 [0.925–0.960] |
| subclass | control | 0.911 [0.874–0.938] |
| subclass | disease | 0.920 [0.887–0.944] |

### Study Variance / Between-Study Heterogeneity

**subclass — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subclass | Pericyte | 6 | 0.074 | 0.027 | 0.967 | 0.073 | Label escape |
| subclass | L5 ET | 7 | 0.574 | 0.322 | 0.89 | 0.553 | Study variance |
| subclass | SNCG | 7 | 0.653 | 0.086 | 0.79 | 0.711 | — |
| subclass | VLMC | 6 | 0.686 | 0.147 | 0.797 | 0.769 | — |

### F1 vs Compute Trade-off (per taxonomy level)

- **global**: 12 Pareto-optimal configs span F1 0.953–0.992 and 0.04–0.04 hours. Cheapest: **scVI / Human MC SMART-seq / ss=50** (F1=0.953, 0.04 h). Best F1: **scVI / Whole cortex / ss=500** (F1=0.992, 0.04 h) — +0.039 F1 costs +0.00 h.
- **family**: 18 Pareto-optimal configs span F1 0.927–0.986 and 0.04–0.04 hours. Cheapest: **scVI / Human MC SMART-seq / ss=50** (F1=0.927, 0.04 h). Best F1: **scVI / SEA-AD DLPFC / ss=500** (F1=0.986, 0.04 h) — +0.059 F1 costs +0.00 h.
- **class**: 14 Pareto-optimal configs span F1 0.745–0.945 and 0.04–0.04 hours. Cheapest: **scVI / Human MC SMART-seq / ss=50** (F1=0.745, 0.04 h). Best F1: **scVI / SEA-AD DLPFC / ss=500** (F1=0.945, 0.04 h) — +0.201 F1 costs +0.00 h.
- **subclass**: 13 Pareto-optimal configs span F1 0.732–0.868 and 0.04–0.04 hours. Cheapest: **scVI / Human MC SMART-seq / ss=50** (F1=0.732, 0.04 h). Best F1: **scVI / SEA-AD DLPFC / ss=500** (F1=0.868, 0.04 h) — +0.136 F1 costs +0.00 h.

### Computational Time

| method | step | subsample_ref | mean_duration | mean_memory |
| --- | --- | --- | --- | --- |
| scVI | Query Processing | 50 | 0.022 | 0.02 |
| scVI | Query Processing | 100 | 0.022 | 0.02 |
| scVI | Query Processing | 500 | 0.022 | 0.02 |
| Seurat | Prediction | 50 | 0.018 | 0.019 |
| Seurat | Prediction | 100 | 0.019 | 0.017 |
| Seurat | Prediction | 500 | 0.028 | 0.02 |
| Seurat | Query Processing | 50 | 0.021 | 0.03 |
| Seurat | Query Processing | 100 | 0.021 | 0.03 |
| Seurat | Query Processing | 500 | 0.021 | 0.03 |
| Seurat | Ref Processing | 50 | 0.027 | 0.03 |
| Seurat | Ref Processing | 100 | 0.042 | 0.036 |
| Seurat | Ref Processing | 500 | 0.112 | 0.032 |
| scVI | Prediction | 50 | 0.018 | 0.013 |
| scVI | Prediction | 100 | 0.018 | 0.013 |
| scVI | Prediction | 500 | 0.019 | 0.013 |


---
