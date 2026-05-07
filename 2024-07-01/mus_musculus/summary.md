# Cell-Type Annotation Benchmarking: Results Summary


Generated from: `/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2024-07-01/mus_musculus/100/dataset_id/SCT/gap_false/`

> *AI-generated report, 2026-05-04*

---

## mus_musculus

**Organism:** mus_musculus  
**Model formula:** `macro f1 ~ reference + method + cutoff + subsample ref + treatment state + method:cutoff + reference:method`  
**Pipeline:** new (scvi_rf + scvi_knn + seurat)

### Study Cohort

| study | treatment | sex | Region | Samples | Cells | Subclasses |
| --- | --- | --- | --- | --- | --- | --- |
| GSE124952 | saline, None, cocaine | male | prefrontal cortex | 15 | 1500 | 5 |
| GSE181021.2 | Setd1a CRISPR-Cas9, None | male | prefrontal cortex | 4 | 400 | 5 |
| GSE185454 | HDACi - CFC, Veh - CFC | nan | hippocampus (DG) | 4 | 400 | 7 |
| GSE199460.2 | nan | nan | brain | 2 | 198 | 1 |
| GSE214244.1 | nan | male | entorhinal cortex | 3 | 300 | 6 |
| GSE247339.1 | sham, TBI, T4 | male | Ammon's horn | 21 | 2089 | 8 |
| GSE247339.2 | T4, TBI, sham | male | cerebral cortex | 20 | 1993 | 8 |

### Method Performance (model-adjusted marginal means)

| key | seurat | scvi_rf | scvi_knn |
| --- | --- | --- | --- |
| global | 0.920 [0.852–0.958] | 0.943 [0.894–0.971] | 0.929 [0.869–0.963] |
| family | 0.889 [0.843–0.923] | 0.910 [0.871–0.938] | 0.903 [0.862–0.933] |
| class | 0.813 [0.714–0.884] | 0.817 [0.719–0.886] | 0.804 [0.701–0.877] |
| subclass | 0.809 [0.713–0.878] | 0.804 [0.706–0.874] | 0.795 [0.695–0.868] |

### Method Pairwise Contrasts

| key | contrast | odds.ratio | p.value |
| --- | --- | --- | --- |
| global | seurat / scvi_rf | 0.686 | < 1e-300 |
| global | seurat / scvi_knn | 0.867 | < 1e-13 |
| global | scvi_rf / scvi_knn | 1.263 | < 1e-300 |
| family | seurat / scvi_rf | 0.797 | < 1e-300 |
| family | seurat / scvi_knn | 0.86 | < 1e-13 |
| family | scvi_rf / scvi_knn | 1.079 | < 1e-4 |
| class | seurat / scvi_rf | 0.974 | 0.197 |
| class | seurat / scvi_knn | 1.062 | < 1e-3 |
| class | scvi_rf / scvi_knn | 1.091 | < 1e-7 |
| subclass | seurat / scvi_rf | 1.035 | 0.055 |
| subclass | seurat / scvi_knn | 1.093 | < 1e-8 |
| subclass | scvi_rf / scvi_knn | 1.056 | < 1e-3 |

### Cutoff Sensitivity (method × cutoff EMMs)

| key | cutoff | scvi_knn | scvi_rf | seurat |
| --- | --- | --- | --- | --- |
| global | 0.0 | 0.924 | 0.939 | 0.913 |
| global | 0.05 | 0.919 | 0.924 | 0.91 |
| global | 0.1 | 0.914 | 0.906 | 0.907 |
| global | 0.15 | 0.908 | 0.884 | 0.903 |
| global | 0.2 | 0.902 | 0.859 | 0.9 |
| global | 0.25 | 0.896 | 0.828 | 0.896 |
| global | 0.5 | 0.86 | 0.602 | 0.877 |
| global | 0.75 | 0.813 | 0.323 | 0.854 |
| family | 0.0 | 0.901 | 0.907 | 0.886 |
| family | 0.05 | 0.897 | 0.89 | 0.884 |
| family | 0.1 | 0.894 | 0.87 | 0.881 |
| family | 0.15 | 0.89 | 0.846 | 0.878 |
| family | 0.2 | 0.887 | 0.82 | 0.876 |
| family | 0.25 | 0.883 | 0.79 | 0.873 |
| family | 0.5 | 0.863 | 0.591 | 0.858 |
| family | 0.75 | 0.84 | 0.358 | 0.842 |
| class | 0.0 | 0.802 | 0.815 | 0.811 |
| class | 0.05 | 0.799 | 0.792 | 0.809 |
| class | 0.1 | 0.795 | 0.766 | 0.808 |
| class | 0.15 | 0.792 | 0.738 | 0.806 |
| class | 0.2 | 0.789 | 0.709 | 0.804 |
| class | 0.25 | 0.786 | 0.677 | 0.802 |
| class | 0.5 | 0.769 | 0.5 | 0.794 |
| class | 0.75 | 0.751 | 0.322 | 0.785 |
| subclass | 0.0 | 0.792 | 0.801 | 0.806 |
| subclass | 0.05 | 0.789 | 0.777 | 0.805 |
| subclass | 0.1 | 0.786 | 0.751 | 0.803 |
| subclass | 0.15 | 0.783 | 0.723 | 0.801 |
| subclass | 0.2 | 0.779 | 0.694 | 0.8 |
| subclass | 0.25 | 0.776 | 0.663 | 0.798 |
| subclass | 0.5 | 0.76 | 0.49 | 0.79 |
| subclass | 0.75 | 0.743 | 0.319 | 0.781 |

### Reference × Method Performance

| key | ref_short | scvi_knn | scvi_rf | seurat |
| --- | --- | --- | --- | --- |
| global | Cortical+Hipp. 10x | 0.94 | 0.954 | 0.963 |
| global | Cortical+Hipp. SSv4 | 0.913 | 0.922 | 0.882 |
| global | Motor cortex | 0.931 | 0.947 | 0.917 |
| global | Whole cortex | 0.931 | 0.946 | 0.888 |
| family | Cortical+Hipp. 10x | 0.929 | 0.94 | 0.936 |
| family | Cortical+Hipp. SSv4 | 0.895 | 0.875 | 0.873 |
| family | Motor cortex | 0.922 | 0.932 | 0.911 |
| family | Whole cortex | 0.854 | 0.873 | 0.801 |
| class | Cortical+Hipp. 10x | 0.883 | 0.897 | 0.89 |
| class | Cortical+Hipp. SSv4 | 0.833 | 0.794 | 0.807 |
| class | Motor cortex | 0.757 | 0.807 | 0.846 |
| class | Whole cortex | 0.706 | 0.74 | 0.659 |
| subclass | Cortical+Hipp. 10x | 0.871 | 0.884 | 0.888 |
| subclass | Cortical+Hipp. SSv4 | 0.827 | 0.782 | 0.803 |
| subclass | Motor cortex | 0.751 | 0.794 | 0.842 |
| subclass | Whole cortex | 0.698 | 0.726 | 0.651 |

### Reference Ranking (mean EMM across methods and keys)

| reference | mean_emm |
| --- | --- |
| Cortical+Hipp. 10x | 0.915 |
| Motor cortex | 0.863 |
| Cortical+Hipp. SSv4 | 0.851 |
| Whole cortex | 0.789 |

### Reference Coverage Trade-off (intersection-restricted)

_Computed from `label_cutoff_summary.tsv` at cutoff=0.0, subsample_ref=500. The new pipeline writes NaN F1 where `ref_support == 0`, so per-reference macro F1 averages over different label sets, `macro_F1_intersection` is the fair comparator across references; `macro_F1_emm` is the raw model estimate kept for context._

**global, scvi_knn** (intersection size: 2)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.931 | 3 | 0.874 | 0 |
| Motor cortex | 0.931 | 3 | 0.853 | 0 |
| Cortical+Hipp. 10x | 0.94 | 2 | 0.844 | 1 |
| Cortical+Hipp. SSv4 | 0.913 | 2 | 0.779 | 1 |

**global, scvi_rf** (intersection size: 2)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.946 | 3 | 0.877 | 0 |
| Motor cortex | 0.947 | 3 | 0.855 | 0 |
| Cortical+Hipp. 10x | 0.954 | 2 | 0.823 | 1 |
| Cortical+Hipp. SSv4 | 0.922 | 2 | 0.763 | 1 |

**global, seurat** (intersection size: 2)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.888 | 3 | 0.915 | 0 |
| Cortical+Hipp. 10x | 0.963 | 2 | 0.886 | 1 |
| Motor cortex | 0.917 | 3 | 0.874 | 0 |
| Cortical+Hipp. SSv4 | 0.882 | 2 | 0.6 | 1 |

**family, scvi_knn** (intersection size: 6)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.854 | 8 | 0.899 | 0 |
| Motor cortex | 0.922 | 7 | 0.895 | 2 |
| Cortical+Hipp. 10x | 0.929 | 6 | 0.889 | 3 |
| Cortical+Hipp. SSv4 | 0.895 | 6 | 0.851 | 3 |

**family, scvi_rf** (intersection size: 6)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Motor cortex | 0.932 | 7 | 0.894 | 2 |
| Whole cortex | 0.873 | 8 | 0.886 | 0 |
| Cortical+Hipp. 10x | 0.94 | 6 | 0.876 | 3 |
| Cortical+Hipp. SSv4 | 0.875 | 6 | 0.817 | 3 |

**family, seurat** (intersection size: 6)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Motor cortex | 0.911 | 7 | 0.914 | 2 |
| Whole cortex | 0.801 | 8 | 0.911 | 0 |
| Cortical+Hipp. 10x | 0.936 | 6 | 0.903 | 3 |
| Cortical+Hipp. SSv4 | 0.873 | 6 | 0.675 | 3 |

**class, scvi_knn** (intersection size: 5)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.706 | 9 | 0.743 | 0 |
| Cortical+Hipp. 10x | 0.883 | 6 | 0.728 | 4 |
| Motor cortex | 0.757 | 7 | 0.61 | 3 |
| Cortical+Hipp. SSv4 | 0.833 | 6 | 0.599 | 4 |

**class, scvi_rf** (intersection size: 5)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.74 | 9 | 0.681 | 0 |
| Cortical+Hipp. 10x | 0.897 | 6 | 0.673 | 4 |
| Motor cortex | 0.807 | 7 | 0.628 | 3 |
| Cortical+Hipp. SSv4 | 0.794 | 6 | 0.558 | 4 |

**class, seurat** (intersection size: 5)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Cortical+Hipp. 10x | 0.89 | 6 | 0.751 | 4 |
| Whole cortex | 0.659 | 9 | 0.743 | 0 |
| Motor cortex | 0.846 | 7 | 0.595 | 3 |
| Cortical+Hipp. SSv4 | 0.807 | 6 | 0.429 | 4 |

**subclass, scvi_knn** (intersection size: 5)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.698 | 12 | 0.745 | 0 |
| Cortical+Hipp. 10x | 0.871 | 8 | 0.73 | 6 |
| Motor cortex | 0.751 | 8 | 0.613 | 8 |
| Cortical+Hipp. SSv4 | 0.827 | 8 | 0.606 | 6 |

**subclass, scvi_rf** (intersection size: 5)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.726 | 12 | 0.676 | 0 |
| Cortical+Hipp. 10x | 0.884 | 8 | 0.671 | 6 |
| Motor cortex | 0.794 | 8 | 0.629 | 8 |
| Cortical+Hipp. SSv4 | 0.782 | 8 | 0.556 | 6 |

**subclass, seurat** (intersection size: 5)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Cortical+Hipp. 10x | 0.888 | 8 | 0.755 | 6 |
| Whole cortex | 0.651 | 12 | 0.749 | 0 |
| Motor cortex | 0.842 | 8 | 0.6 | 8 |
| Cortical+Hipp. SSv4 | 0.803 | 8 | 0.436 | 6 |

### Reference Subsample Size

| key | subsample_ref | EMM |
| --- | --- | --- |
| global | 500 | 0.931 [0.873–0.964] |
| family | 500 | 0.901 [0.859–0.932] |
| class | 500 | 0.812 [0.712–0.883] |
| subclass | 500 | 0.803 [0.705–0.874] |

### Biological Covariates

**treatment_state**

| key | treatment_state | EMM |
| --- | --- | --- |
| global | no treatment | 0.935 [0.879–0.966] |
| global | treatment | 0.928 [0.866–0.962] |
| family | no treatment | 0.900 [0.857–0.931] |
| family | treatment | 0.902 [0.861–0.933] |
| class | no treatment | 0.803 [0.700–0.877] |
| class | treatment | 0.820 [0.723–0.888] |
| subclass | no treatment | 0.793 [0.692–0.867] |
| subclass | treatment | 0.812 [0.717–0.880] |

### Cell-Type Rankings (best config per label)

| key | label | method | reference | subsample_ref | mean_f1_across_studies | win_fraction | n_studies | mean_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| global | Neural stem cell | scvi_knn | Motor cortex | 500 | 0.514 | 0.5 | 2 | 3.702991452991453 |
| global | Neuron | seurat | Cortical+Hipp. 10x | 500 | 0.882 | 0.333 | 6 | 39.80992063492064 |
| global | Non-neuron | seurat | Cortical+Hipp. 10x | 500 | 0.992 | 0.429 | 7 | 64.7561224489796 |
| family | Astrocyte | seurat | Cortical+Hipp. 10x | 500 | 0.943 | 0.667 | 6 | 10.332539682539682 |
| family | CNS macrophage | scvi_knn | Cortical+Hipp. 10x | 100 | 0.983 | 0.5 | 6 | 8.907142857142857 |
| family | GABAergic | seurat | Cortical+Hipp. SSv4 | 50 | 0.99 | 0.5 | 4 | 6.245833333333334 |
| family | Glutamatergic | seurat | Whole cortex | 500 | 0.892 | 0.5 | 6 | 33.645370370370365 |
| family | Neural stem cell | scvi_knn | Motor cortex | 500 | 0.514 | 0.5 | 2 | 3.702991452991453 |
| family | OPC | scvi_knn | Whole cortex | 100 | 0.277 | 0.333 | 6 | 8.003535353535353 |
| family | Oligodendrocyte | seurat | Motor cortex | 100 | 0.974 | 0.5 | 6 | 17.315079365079367 |
| family | Vascular | seurat | Cortical+Hipp. 10x | 500 | 0.977 | 0.333 | 6 | 31.713492063492065 |
| class | Astrocyte | seurat | Cortical+Hipp. 10x | 500 | 0.943 | 0.667 | 6 | 10.332539682539682 |
| class | Cajal-Retzius cell | seurat | Cortical+Hipp. 10x | 50 | 0.992 | 1.0 | 2 | 1.4444444444444444 |
| class | Hippocampal neuron | scvi_knn | Cortical+Hipp. 10x | 100 | 0.996 | 1.0 | 1 | 65.5 |
| class | Macrophage | scvi_rf | Cortical+Hipp. SSv4 | 500 | 0.263 | 0.5 | 2 | 2.1319444444444446 |
| class | Microglia | seurat | Whole cortex | 500 | 0.459 | 0.167 | 6 | 8.315873015873017 |
| class | Neural stem cell | scvi_knn | Motor cortex | 100 | 0.555 | 0.0 | 2 | 3.702991452991453 |
| class | OPC | scvi_knn | Whole cortex | 100 | 0.277 | 0.333 | 6 | 8.003535353535353 |
| class | Oligodendrocyte | seurat | Motor cortex | 100 | 0.974 | 0.5 | 6 | 17.315079365079367 |
| class | Vascular | seurat | Cortical+Hipp. 10x | 500 | 0.977 | 0.333 | 6 | 31.713492063492065 |
| subclass | Astrocyte | seurat | Cortical+Hipp. 10x | 500 | 0.943 | 0.667 | 6 | 10.332539682539682 |
| subclass | CA1-ProS | seurat | Whole cortex | 100 | 0.933 | 1.0 | 1 | 19.5 |
| subclass | CA3 | seurat | Whole cortex | 100 | 0.943 | 1.0 | 1 | 11.5 |
| subclass | Cajal-Retzius cell | seurat | Cortical+Hipp. 10x | 50 | 0.992 | 1.0 | 2 | 1.4444444444444444 |
| subclass | DG | seurat | Whole cortex | 500 | 0.996 | 1.0 | 1 | 34.5 |
| subclass | Endothelial | seurat | Cortical+Hipp. 10x | 500 | 0.986 | 0.333 | 6 | 27.807142857142853 |
| subclass | Macrophage | scvi_rf | Motor cortex | 500 | 0.247 | 0.0 | 2 | 2.1319444444444446 |
| subclass | Microglia | seurat | Whole cortex | 500 | 0.459 | 0.167 | 6 | 8.315873015873017 |
| subclass | Neural stem cell | scvi_knn | Motor cortex | 100 | 0.555 | 0.0 | 2 | 3.702991452991453 |
| subclass | OPC | scvi_knn | Whole cortex | 100 | 0.277 | 0.333 | 6 | 8.003535353535353 |
| subclass | Oligodendrocyte | seurat | Motor cortex | 100 | 0.974 | 0.5 | 6 | 17.315079365079367 |
| subclass | Pericyte | scvi_knn | Motor cortex | 500 | 0.933 | 1.0 | 1 | 2.0 |

### Reference Cell-Type Coverage

**global**

| label | All - A single-cell transcriptomic… | Motor cortex | Cortical+Hipp. 10x | Cortical+Hipp. SSv4 | Whole cortex |
| --- | --- | --- | --- | --- | --- |
| Neural stem cell | 248 | 246 | 0 | 0 | 494 |
| Neuron | 0 | 343823 | 1149359 | 64794 | 1557976 |
| Non-neuron | 19537 | 56301 | 15241 | 1799 | 92878 |

**family**

| label | All - A single-cell transcriptomic… | Motor cortex | Cortical+Hipp. 10x | Cortical+Hipp. SSv4 | Whole cortex |
| --- | --- | --- | --- | --- | --- |
| Astrocyte | 592 | 18905 | 3899 | 963 | 24359 |
| CNS macrophage | 13580 | 8463 | 955 | 177 | 23175 |
| GABAergic | 0 | 61650 | 177594 | 20531 | 259775 |
| Glutamatergic | 0 | 282173 | 971765 | 44263 | 1298201 |
| Leukocyte | 188 | 0 | 0 | 0 | 188 |
| Neural stem cell | 248 | 246 | 0 | 0 | 494 |
| OPC | 312 | 0 | 0 | 0 | 312 |
| Oligodendrocyte | 2094 | 21549 | 8987 | 229 | 32859 |
| Vascular | 2771 | 7384 | 1400 | 430 | 11985 |

**class**

| label | All - A single-cell transcriptomic… | Motor cortex | Cortical+Hipp. 10x | Cortical+Hipp. SSv4 | Whole cortex |
| --- | --- | --- | --- | --- | --- |
| Astrocyte | 592 | 18905 | 3899 | 963 | 24359 |
| Cajal-Retzius cell | 0 | 16 | 277 | 38 | 331 |
| Hippocampal neuron | 0 | 0 | 81035 | 4990 | 86025 |
| L2/3-6 IT | 0 | 194564 | 645985 | 27175 | 867724 |
| LAMP5 | 0 | 12656 | 42144 | 4430 | 59230 |
| Leukocyte | 188 | 0 | 0 | 0 | 188 |
| Macrophage | 312 | 8408 | 955 | 177 | 9852 |
| Microglia | 13268 | 55 | 0 | 0 | 13323 |
| Neural stem cell | 248 | 246 | 0 | 0 | 494 |
| OPC | 312 | 0 | 0 | 0 | 312 |
| Oligodendrocyte | 2094 | 21549 | 8987 | 229 | 32859 |
| PVALB | 0 | 14706 | 30461 | 3581 | 48748 |
| SNCG | 0 | 2594 | 13877 | 1419 | 17890 |
| SST | 0 | 15733 | 47428 | 5366 | 68527 |
| VIP | 0 | 15961 | 43684 | 5735 | 65380 |
| Vascular | 2771 | 7384 | 1400 | 430 | 11985 |
| deep layer non-IT | 0 | 87593 | 244468 | 12060 | 344121 |

**subclass**

| label | All - A single-cell transcriptomic… | Motor cortex | Cortical+Hipp. 10x | Cortical+Hipp. SSv4 | Whole cortex |
| --- | --- | --- | --- | --- | --- |
| Astrocyte | 592 | 18905 | 3899 | 963 | 24359 |
| CA1-ProS | 0 | 0 | 15897 | 1704 | 17601 |
| CA2-IG-FC | 0 | 0 | 328 | 19 | 347 |
| CA3 | 0 | 0 | 1675 | 322 | 1997 |
| CT | 0 | 62674 | 154521 | 5501 | 222696 |
| Cajal-Retzius cell | 0 | 16 | 277 | 38 | 331 |
| DG | 0 | 0 | 58948 | 2474 | 61422 |
| Endothelial | 2232 | 3483 | 960 | 193 | 6868 |
| Ependymal | 55 | 0 | 0 | 0 | 55 |
| L2/3-6 IT | 0 | 194564 | 645985 | 27175 | 867724 |
| L5 ET | 0 | 6643 | 18443 | 1787 | 26873 |
| L6b | 0 | 5801 | 35319 | 2348 | 43468 |
| LAMP5 | 0 | 12656 | 42144 | 4430 | 59230 |
| Leukocyte | 188 | 0 | 0 | 0 | 188 |
| Macrophage | 312 | 8408 | 955 | 177 | 9852 |
| Microglia | 13268 | 55 | 0 | 0 | 13323 |
| NP | 0 | 12475 | 36185 | 2424 | 51084 |
| Neural stem cell | 248 | 246 | 0 | 0 | 494 |
| OPC | 312 | 0 | 0 | 0 | 312 |
| Oligodendrocyte | 2094 | 21549 | 8987 | 229 | 32859 |
| PVALB | 0 | 14706 | 30461 | 3581 | 48748 |
| Pericyte | 484 | 1450 | 0 | 0 | 1934 |
| SMC | 0 | 47 | 288 | 121 | 456 |
| SNCG | 0 | 2594 | 13877 | 1419 | 17890 |
| SST | 0 | 15733 | 47428 | 5366 | 68527 |
| SUB-ProS | 0 | 0 | 4187 | 471 | 4658 |
| VIP | 0 | 15961 | 43684 | 5735 | 65380 |
| VLMC | 0 | 2404 | 152 | 116 | 2672 |

### Per-Cell-Type Cutoff Sensitivity

### Global

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Non-neuron | scvi_knn | 0.948 | 0.947 | 0.928 | 0.879 |
| Non-neuron | scvi_rf | 0.931 | 0.862 | 0.617 | 0.31 |
| Non-neuron | seurat | 0.926 | 0.925 | 0.92 | 0.878 |
| Neuron | scvi_knn | 0.717 | 0.715 | 0.602 | 0.355 |
| Neuron | scvi_rf | 0.711 | 0.668 | 0.222 | 0.032 |
| Neuron | seurat | 0.707 | 0.708 | 0.672 | 0.523 |
| Neural stem cell | scvi_knn | 0.515 | 0.518 | 0.499 | 0.413 |
| Neural stem cell | scvi_rf | 0.386 | 0.468 | 0.39 | 0.151 |
| Neural stem cell | seurat | 0.256 | 0.254 | 0.215 | 0.135 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Neuron | 0.717 | 0.355 | 0.362 |
| scvi_knn | Neural stem cell | 0.515 | 0.413 | 0.102 |
| scvi_knn | Non-neuron | 0.948 | 0.879 | 0.069 |
| scvi_rf | Neuron | 0.711 | 0.032 | 0.679 |
| scvi_rf | Non-neuron | 0.931 | 0.31 | 0.621 |
| scvi_rf | Neural stem cell | 0.386 | 0.151 | 0.235 |
| seurat | Neuron | 0.707 | 0.523 | 0.184 |
| seurat | Neural stem cell | 0.256 | 0.135 | 0.121 |
| seurat | Non-neuron | 0.926 | 0.878 | 0.048 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Neural stem cell | scvi_knn | 0.0 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.05 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.1 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.15 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.2 | 0.516 | 0.517 | 0.617 |
| Neural stem cell | scvi_knn | 0.25 | 0.518 | 0.522 | 0.617 |
| Neural stem cell | scvi_knn | 0.5 | 0.499 | 0.608 | 0.524 |
| Neural stem cell | scvi_knn | 0.75 | 0.413 | 0.7 | 0.368 |
| Neural stem cell | scvi_rf | 0.0 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.05 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.1 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.15 | 0.4 | 0.304 | 0.746 |
| Neural stem cell | scvi_rf | 0.2 | 0.43 | 0.346 | 0.726 |
| Neural stem cell | scvi_rf | 0.25 | 0.468 | 0.409 | 0.681 |
| Neural stem cell | scvi_rf | 0.5 | 0.39 | 0.727 | 0.335 |
| Neural stem cell | scvi_rf | 0.75 | 0.151 | 0.797 | 0.118 |
| Neural stem cell | seurat | 0.0 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.05 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.1 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.15 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.2 | 0.256 | 0.342 | 0.304 |
| Neural stem cell | seurat | 0.25 | 0.254 | 0.342 | 0.302 |
| Neural stem cell | seurat | 0.5 | 0.215 | 0.367 | 0.229 |
| Neural stem cell | seurat | 0.75 | 0.135 | 0.424 | 0.124 |

### Family

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| CNS macrophage | scvi_knn | 0.96 | 0.96 | 0.951 | 0.927 |
| Vascular | scvi_rf | 0.938 | 0.878 | 0.635 | 0.329 |
| Vascular | scvi_knn | 0.929 | 0.929 | 0.91 | 0.856 |
| CNS macrophage | scvi_rf | 0.928 | 0.944 | 0.761 | 0.355 |
| CNS macrophage | seurat | 0.928 | 0.928 | 0.923 | 0.814 |
| GABAergic | seurat | 0.916 | 0.916 | 0.876 | 0.705 |
| Vascular | seurat | 0.906 | 0.906 | 0.898 | 0.848 |
| Astrocyte | scvi_knn | 0.869 | 0.869 | 0.852 | 0.79 |
| GABAergic | scvi_knn | 0.862 | 0.863 | 0.86 | 0.742 |
| Astrocyte | seurat | 0.861 | 0.861 | 0.863 | 0.858 |
| Oligodendrocyte | scvi_knn | 0.853 | 0.854 | 0.861 | 0.861 |
| Astrocyte | scvi_rf | 0.834 | 0.751 | 0.517 | 0.225 |
| Oligodendrocyte | seurat | 0.833 | 0.833 | 0.831 | 0.831 |
| GABAergic | scvi_rf | 0.82 | 0.783 | 0.429 | 0.126 |
| Glutamatergic | seurat | 0.798 | 0.798 | 0.771 | 0.634 |
| Glutamatergic | scvi_rf | 0.788 | 0.761 | 0.316 | 0.047 |
| Oligodendrocyte | scvi_rf | 0.787 | 0.744 | 0.466 | 0.21 |
| Glutamatergic | scvi_knn | 0.78 | 0.778 | 0.623 | 0.371 |
| Neural stem cell | scvi_knn | 0.515 | 0.518 | 0.499 | 0.413 |
| Neural stem cell | scvi_rf | 0.386 | 0.468 | 0.39 | 0.151 |
| OPC | scvi_knn | 0.262 | 0.261 | 0.175 | 0.048 |
| Neural stem cell | seurat | 0.256 | 0.254 | 0.215 | 0.135 |
| OPC | seurat | 0.079 | 0.078 | 0.062 | 0.038 |
| OPC | scvi_rf | 0.06 | 0.038 | 0.0 | 0.0 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Glutamatergic | 0.78 | 0.371 | 0.409 |
| scvi_knn | OPC | 0.262 | 0.048 | 0.214 |
| scvi_knn | GABAergic | 0.862 | 0.742 | 0.12 |
| scvi_knn | Neural stem cell | 0.515 | 0.413 | 0.102 |
| scvi_knn | Astrocyte | 0.869 | 0.79 | 0.079 |
| scvi_rf | Glutamatergic | 0.788 | 0.047 | 0.741 |
| scvi_rf | GABAergic | 0.82 | 0.126 | 0.694 |
| scvi_rf | Vascular | 0.938 | 0.329 | 0.609 |
| scvi_rf | Astrocyte | 0.834 | 0.225 | 0.609 |
| scvi_rf | Oligodendrocyte | 0.787 | 0.21 | 0.577 |
| seurat | GABAergic | 0.916 | 0.705 | 0.211 |
| seurat | Glutamatergic | 0.798 | 0.634 | 0.164 |
| seurat | Neural stem cell | 0.256 | 0.135 | 0.121 |
| seurat | CNS macrophage | 0.928 | 0.814 | 0.114 |
| seurat | Vascular | 0.906 | 0.848 | 0.058 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Neural stem cell | scvi_knn | 0.0 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.05 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.1 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.15 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.2 | 0.516 | 0.517 | 0.617 |
| Neural stem cell | scvi_knn | 0.25 | 0.518 | 0.522 | 0.617 |
| Neural stem cell | scvi_knn | 0.5 | 0.499 | 0.608 | 0.524 |
| Neural stem cell | scvi_knn | 0.75 | 0.413 | 0.7 | 0.368 |
| Neural stem cell | scvi_rf | 0.0 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.05 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.1 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.15 | 0.4 | 0.304 | 0.746 |
| Neural stem cell | scvi_rf | 0.2 | 0.43 | 0.346 | 0.726 |
| Neural stem cell | scvi_rf | 0.25 | 0.468 | 0.409 | 0.681 |
| Neural stem cell | scvi_rf | 0.5 | 0.39 | 0.727 | 0.335 |
| Neural stem cell | scvi_rf | 0.75 | 0.151 | 0.797 | 0.118 |
| Neural stem cell | seurat | 0.0 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.05 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.1 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.15 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.2 | 0.256 | 0.342 | 0.304 |
| Neural stem cell | seurat | 0.25 | 0.254 | 0.342 | 0.302 |
| Neural stem cell | seurat | 0.5 | 0.215 | 0.367 | 0.229 |
| Neural stem cell | seurat | 0.75 | 0.135 | 0.424 | 0.124 |
| OPC | scvi_knn | 0.0 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.05 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.1 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.15 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.2 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.25 | 0.261 | 0.901 | 0.217 |
| OPC | scvi_knn | 0.5 | 0.175 | 0.849 | 0.148 |
| OPC | scvi_knn | 0.75 | 0.048 | 0.847 | 0.036 |
| OPC | scvi_rf | 0.0 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.05 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.1 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.15 | 0.058 | 0.996 | 0.042 |
| OPC | scvi_rf | 0.2 | 0.05 | 0.994 | 0.037 |
| OPC | scvi_rf | 0.25 | 0.038 | 1.0 | 0.029 |
| OPC | scvi_rf | 0.5 | 0.0 | nan | 0.0 |
| OPC | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| OPC | seurat | 0.0 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.05 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.1 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.15 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.2 | 0.078 | 0.252 | 0.083 |
| OPC | seurat | 0.25 | 0.078 | 0.252 | 0.083 |
| OPC | seurat | 0.5 | 0.062 | 0.275 | 0.065 |
| OPC | seurat | 0.75 | 0.038 | 0.809 | 0.034 |

### Class

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Hippocampal neuron | scvi_knn | 0.972 | 0.971 | 0.895 | 0.717 |
| Vascular | scvi_rf | 0.938 | 0.878 | 0.635 | 0.329 |
| Hippocampal neuron | scvi_rf | 0.937 | 0.906 | 0.49 | 0.101 |
| Vascular | scvi_knn | 0.929 | 0.929 | 0.91 | 0.856 |
| Vascular | seurat | 0.906 | 0.906 | 0.898 | 0.848 |
| Astrocyte | scvi_knn | 0.869 | 0.869 | 0.852 | 0.79 |
| Astrocyte | seurat | 0.861 | 0.861 | 0.863 | 0.858 |
| Oligodendrocyte | scvi_knn | 0.853 | 0.854 | 0.861 | 0.861 |
| Hippocampal neuron | seurat | 0.836 | 0.836 | 0.825 | 0.781 |
| Astrocyte | scvi_rf | 0.834 | 0.751 | 0.517 | 0.225 |
| Oligodendrocyte | seurat | 0.833 | 0.833 | 0.831 | 0.831 |
| Oligodendrocyte | scvi_rf | 0.787 | 0.744 | 0.466 | 0.21 |
| Cajal-Retzius cell | scvi_knn | 0.564 | 0.564 | 0.445 | 0.235 |
| Neural stem cell | scvi_knn | 0.515 | 0.518 | 0.499 | 0.413 |
| Microglia | seurat | 0.456 | 0.456 | 0.453 | 0.352 |
| Cajal-Retzius cell | seurat | 0.453 | 0.453 | 0.42 | 0.243 |
| Neural stem cell | scvi_rf | 0.386 | 0.468 | 0.39 | 0.151 |
| Cajal-Retzius cell | scvi_rf | 0.365 | 0.242 | 0.02 | 0.0 |
| OPC | scvi_knn | 0.262 | 0.261 | 0.175 | 0.048 |
| Neural stem cell | seurat | 0.256 | 0.254 | 0.215 | 0.135 |
| Macrophage | scvi_rf | 0.242 | 0.224 | 0.149 | 0.057 |
| Macrophage | scvi_knn | 0.212 | 0.212 | 0.204 | 0.172 |
| Macrophage | seurat | 0.179 | 0.179 | 0.17 | 0.146 |
| OPC | seurat | 0.079 | 0.078 | 0.062 | 0.038 |
| OPC | scvi_rf | 0.06 | 0.038 | 0.0 | 0.0 |
| Microglia | scvi_rf | 0.01 | 0.006 | 0.0 | 0.0 |
| Microglia | scvi_knn | 0.0 | 0.0 | 0.0 | 0.0 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Cajal-Retzius cell | 0.564 | 0.235 | 0.329 |
| scvi_knn | Hippocampal neuron | 0.972 | 0.717 | 0.255 |
| scvi_knn | OPC | 0.262 | 0.048 | 0.214 |
| scvi_knn | Neural stem cell | 0.515 | 0.413 | 0.102 |
| scvi_knn | Astrocyte | 0.869 | 0.79 | 0.079 |
| scvi_rf | Hippocampal neuron | 0.937 | 0.101 | 0.836 |
| scvi_rf | Vascular | 0.938 | 0.329 | 0.609 |
| scvi_rf | Astrocyte | 0.834 | 0.225 | 0.609 |
| scvi_rf | Oligodendrocyte | 0.787 | 0.21 | 0.577 |
| scvi_rf | Cajal-Retzius cell | 0.365 | 0.0 | 0.365 |
| seurat | Cajal-Retzius cell | 0.453 | 0.243 | 0.21 |
| seurat | Neural stem cell | 0.256 | 0.135 | 0.121 |
| seurat | Microglia | 0.456 | 0.352 | 0.104 |
| seurat | Vascular | 0.906 | 0.848 | 0.058 |
| seurat | Hippocampal neuron | 0.836 | 0.781 | 0.055 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Cajal-Retzius cell | scvi_knn | 0.0 | 0.564 | 1.0 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.05 | 0.564 | 1.0 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.1 | 0.564 | 1.0 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.15 | 0.564 | 1.0 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.2 | 0.564 | 1.0 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.25 | 0.564 | 1.0 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.5 | 0.445 | 1.0 | 0.419 |
| Cajal-Retzius cell | scvi_knn | 0.75 | 0.235 | 1.0 | 0.22 |
| Cajal-Retzius cell | scvi_rf | 0.0 | 0.365 | 1.0 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.05 | 0.365 | 1.0 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.1 | 0.365 | 1.0 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.15 | 0.365 | 1.0 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.2 | 0.343 | 1.0 | 0.312 |
| Cajal-Retzius cell | scvi_rf | 0.25 | 0.242 | 1.0 | 0.216 |
| Cajal-Retzius cell | scvi_rf | 0.5 | 0.02 | 1.0 | 0.015 |
| Cajal-Retzius cell | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| Cajal-Retzius cell | seurat | 0.0 | 0.453 | 0.929 | 0.437 |
| Cajal-Retzius cell | seurat | 0.05 | 0.453 | 0.929 | 0.437 |
| Cajal-Retzius cell | seurat | 0.1 | 0.453 | 0.929 | 0.437 |
| Cajal-Retzius cell | seurat | 0.15 | 0.453 | 0.929 | 0.437 |
| Cajal-Retzius cell | seurat | 0.2 | 0.453 | 0.929 | 0.437 |
| Cajal-Retzius cell | seurat | 0.25 | 0.453 | 0.929 | 0.437 |
| Cajal-Retzius cell | seurat | 0.5 | 0.42 | 0.901 | 0.404 |
| Cajal-Retzius cell | seurat | 0.75 | 0.243 | 0.878 | 0.229 |
| Macrophage | scvi_knn | 0.0 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.05 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.1 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.15 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.2 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.25 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.5 | 0.204 | 0.127 | 0.719 |
| Macrophage | scvi_knn | 0.75 | 0.172 | 0.11 | 0.586 |
| Macrophage | scvi_rf | 0.0 | 0.242 | 0.148 | 0.874 |
| Macrophage | scvi_rf | 0.05 | 0.242 | 0.148 | 0.874 |
| Macrophage | scvi_rf | 0.1 | 0.242 | 0.148 | 0.874 |
| Macrophage | scvi_rf | 0.15 | 0.242 | 0.148 | 0.874 |
| Macrophage | scvi_rf | 0.2 | 0.24 | 0.148 | 0.865 |
| Macrophage | scvi_rf | 0.25 | 0.224 | 0.138 | 0.807 |
| Macrophage | scvi_rf | 0.5 | 0.149 | 0.098 | 0.495 |
| Macrophage | scvi_rf | 0.75 | 0.057 | 0.046 | 0.124 |
| Macrophage | seurat | 0.0 | 0.179 | 0.128 | 0.583 |
| Macrophage | seurat | 0.05 | 0.179 | 0.128 | 0.583 |
| Macrophage | seurat | 0.1 | 0.179 | 0.128 | 0.583 |
| Macrophage | seurat | 0.15 | 0.179 | 0.128 | 0.583 |
| Macrophage | seurat | 0.2 | 0.179 | 0.128 | 0.583 |
| Macrophage | seurat | 0.25 | 0.179 | 0.129 | 0.583 |
| Macrophage | seurat | 0.5 | 0.17 | 0.121 | 0.559 |
| Macrophage | seurat | 0.75 | 0.146 | 0.111 | 0.475 |
| Microglia | scvi_knn | 0.0 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.05 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.1 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.15 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.2 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.25 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.5 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.75 | 0.0 | nan | 0.0 |
| Microglia | scvi_rf | 0.0 | 0.01 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.05 | 0.01 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.1 | 0.01 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.15 | 0.009 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.2 | 0.009 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.25 | 0.006 | 1.0 | 0.004 |
| Microglia | scvi_rf | 0.5 | 0.0 | nan | 0.0 |
| Microglia | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| Microglia | seurat | 0.0 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.05 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.1 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.15 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.2 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.25 | 0.456 | 0.952 | 0.439 |
| Microglia | seurat | 0.5 | 0.453 | 0.954 | 0.435 |
| Microglia | seurat | 0.75 | 0.352 | 0.964 | 0.331 |
| Neural stem cell | scvi_knn | 0.0 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.05 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.1 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.15 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.2 | 0.516 | 0.517 | 0.617 |
| Neural stem cell | scvi_knn | 0.25 | 0.518 | 0.522 | 0.617 |
| Neural stem cell | scvi_knn | 0.5 | 0.499 | 0.608 | 0.524 |
| Neural stem cell | scvi_knn | 0.75 | 0.413 | 0.7 | 0.368 |
| Neural stem cell | scvi_rf | 0.0 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.05 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.1 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.15 | 0.4 | 0.304 | 0.746 |
| Neural stem cell | scvi_rf | 0.2 | 0.43 | 0.346 | 0.726 |
| Neural stem cell | scvi_rf | 0.25 | 0.468 | 0.409 | 0.681 |
| Neural stem cell | scvi_rf | 0.5 | 0.39 | 0.727 | 0.335 |
| Neural stem cell | scvi_rf | 0.75 | 0.151 | 0.797 | 0.118 |
| Neural stem cell | seurat | 0.0 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.05 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.1 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.15 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.2 | 0.256 | 0.342 | 0.304 |
| Neural stem cell | seurat | 0.25 | 0.254 | 0.342 | 0.302 |
| Neural stem cell | seurat | 0.5 | 0.215 | 0.367 | 0.229 |
| Neural stem cell | seurat | 0.75 | 0.135 | 0.424 | 0.124 |
| OPC | scvi_knn | 0.0 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.05 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.1 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.15 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.2 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.25 | 0.261 | 0.901 | 0.217 |
| OPC | scvi_knn | 0.5 | 0.175 | 0.849 | 0.148 |
| OPC | scvi_knn | 0.75 | 0.048 | 0.847 | 0.036 |
| OPC | scvi_rf | 0.0 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.05 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.1 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.15 | 0.058 | 0.996 | 0.042 |
| OPC | scvi_rf | 0.2 | 0.05 | 0.994 | 0.037 |
| OPC | scvi_rf | 0.25 | 0.038 | 1.0 | 0.029 |
| OPC | scvi_rf | 0.5 | 0.0 | nan | 0.0 |
| OPC | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| OPC | seurat | 0.0 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.05 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.1 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.15 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.2 | 0.078 | 0.252 | 0.083 |
| OPC | seurat | 0.25 | 0.078 | 0.252 | 0.083 |
| OPC | seurat | 0.5 | 0.062 | 0.275 | 0.065 |
| OPC | seurat | 0.75 | 0.038 | 0.809 | 0.034 |

### Subclass

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| DG | scvi_knn | 0.958 | 0.958 | 0.95 | 0.885 |
| Endothelial | scvi_knn | 0.949 | 0.949 | 0.937 | 0.905 |
| Endothelial | scvi_rf | 0.939 | 0.892 | 0.66 | 0.349 |
| Endothelial | seurat | 0.935 | 0.935 | 0.932 | 0.901 |
| DG | seurat | 0.881 | 0.881 | 0.881 | 0.877 |
| Astrocyte | scvi_knn | 0.869 | 0.869 | 0.852 | 0.79 |
| Astrocyte | seurat | 0.861 | 0.861 | 0.863 | 0.858 |
| Oligodendrocyte | scvi_knn | 0.853 | 0.854 | 0.861 | 0.861 |
| DG | scvi_rf | 0.844 | 0.837 | 0.49 | 0.127 |
| Astrocyte | scvi_rf | 0.834 | 0.751 | 0.517 | 0.225 |
| Oligodendrocyte | seurat | 0.833 | 0.833 | 0.831 | 0.831 |
| Pericyte | scvi_knn | 0.789 | 0.789 | 0.622 | 0.469 |
| Oligodendrocyte | scvi_rf | 0.787 | 0.744 | 0.466 | 0.21 |
| CA3 | seurat | 0.765 | 0.765 | 0.756 | 0.603 |
| CA1-ProS | scvi_rf | 0.727 | 0.727 | 0.265 | 0.019 |
| CA1-ProS | scvi_knn | 0.693 | 0.693 | 0.541 | 0.238 |
| CA3 | scvi_rf | 0.681 | 0.612 | 0.371 | 0.118 |
| CA1-ProS | seurat | 0.616 | 0.616 | 0.596 | 0.527 |
| CA3 | scvi_knn | 0.613 | 0.611 | 0.509 | 0.301 |
| Pericyte | scvi_rf | 0.567 | 0.567 | 0.276 | 0.028 |
| Cajal-Retzius cell | scvi_knn | 0.561 | 0.563 | 0.445 | 0.235 |
| Pericyte | seurat | 0.556 | 0.556 | 0.481 | 0.283 |
| Neural stem cell | scvi_knn | 0.515 | 0.518 | 0.499 | 0.413 |
| Microglia | seurat | 0.456 | 0.456 | 0.453 | 0.352 |
| Cajal-Retzius cell | seurat | 0.453 | 0.453 | 0.42 | 0.243 |
| Neural stem cell | scvi_rf | 0.386 | 0.468 | 0.39 | 0.151 |
| Cajal-Retzius cell | scvi_rf | 0.355 | 0.241 | 0.02 | 0.0 |
| OPC | scvi_knn | 0.262 | 0.261 | 0.175 | 0.048 |
| Neural stem cell | seurat | 0.256 | 0.254 | 0.215 | 0.135 |
| Macrophage | scvi_rf | 0.235 | 0.223 | 0.149 | 0.057 |
| Macrophage | scvi_knn | 0.212 | 0.212 | 0.204 | 0.172 |
| Macrophage | seurat | 0.178 | 0.178 | 0.17 | 0.146 |
| OPC | seurat | 0.079 | 0.078 | 0.062 | 0.038 |
| OPC | scvi_rf | 0.06 | 0.038 | 0.0 | 0.0 |
| Microglia | scvi_rf | 0.01 | 0.006 | 0.0 | 0.0 |
| Microglia | scvi_knn | 0.0 | 0.0 | 0.0 | 0.0 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | CA1-ProS | 0.693 | 0.238 | 0.455 |
| scvi_knn | Cajal-Retzius cell | 0.561 | 0.235 | 0.326 |
| scvi_knn | Pericyte | 0.789 | 0.469 | 0.32 |
| scvi_knn | CA3 | 0.613 | 0.301 | 0.312 |
| scvi_knn | OPC | 0.262 | 0.048 | 0.214 |
| scvi_rf | DG | 0.844 | 0.127 | 0.717 |
| scvi_rf | CA1-ProS | 0.727 | 0.019 | 0.708 |
| scvi_rf | Astrocyte | 0.834 | 0.225 | 0.609 |
| scvi_rf | Endothelial | 0.939 | 0.349 | 0.59 |
| scvi_rf | Oligodendrocyte | 0.787 | 0.21 | 0.577 |
| seurat | Pericyte | 0.556 | 0.283 | 0.273 |
| seurat | Cajal-Retzius cell | 0.453 | 0.243 | 0.21 |
| seurat | CA3 | 0.765 | 0.603 | 0.162 |
| seurat | Neural stem cell | 0.256 | 0.135 | 0.121 |
| seurat | Microglia | 0.456 | 0.352 | 0.104 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Cajal-Retzius cell | scvi_knn | 0.0 | 0.561 | 0.982 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.05 | 0.561 | 0.982 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.1 | 0.561 | 0.982 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.15 | 0.561 | 0.982 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.2 | 0.561 | 0.994 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.25 | 0.563 | 0.997 | 0.537 |
| Cajal-Retzius cell | scvi_knn | 0.5 | 0.445 | 1.0 | 0.419 |
| Cajal-Retzius cell | scvi_knn | 0.75 | 0.235 | 1.0 | 0.22 |
| Cajal-Retzius cell | scvi_rf | 0.0 | 0.355 | 0.843 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.05 | 0.355 | 0.843 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.1 | 0.355 | 0.843 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.15 | 0.361 | 0.924 | 0.337 |
| Cajal-Retzius cell | scvi_rf | 0.2 | 0.339 | 0.916 | 0.312 |
| Cajal-Retzius cell | scvi_rf | 0.25 | 0.241 | 0.923 | 0.216 |
| Cajal-Retzius cell | scvi_rf | 0.5 | 0.02 | 1.0 | 0.015 |
| Cajal-Retzius cell | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| Cajal-Retzius cell | seurat | 0.0 | 0.453 | 0.895 | 0.437 |
| Cajal-Retzius cell | seurat | 0.05 | 0.453 | 0.895 | 0.437 |
| Cajal-Retzius cell | seurat | 0.1 | 0.453 | 0.895 | 0.437 |
| Cajal-Retzius cell | seurat | 0.15 | 0.453 | 0.895 | 0.437 |
| Cajal-Retzius cell | seurat | 0.2 | 0.453 | 0.895 | 0.437 |
| Cajal-Retzius cell | seurat | 0.25 | 0.453 | 0.895 | 0.437 |
| Cajal-Retzius cell | seurat | 0.5 | 0.42 | 0.901 | 0.404 |
| Cajal-Retzius cell | seurat | 0.75 | 0.243 | 0.878 | 0.229 |
| Macrophage | scvi_knn | 0.0 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.05 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.1 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.15 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.2 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.25 | 0.212 | 0.131 | 0.752 |
| Macrophage | scvi_knn | 0.5 | 0.204 | 0.127 | 0.719 |
| Macrophage | scvi_knn | 0.75 | 0.172 | 0.11 | 0.586 |
| Macrophage | scvi_rf | 0.0 | 0.235 | 0.143 | 0.874 |
| Macrophage | scvi_rf | 0.05 | 0.235 | 0.143 | 0.874 |
| Macrophage | scvi_rf | 0.1 | 0.235 | 0.143 | 0.874 |
| Macrophage | scvi_rf | 0.15 | 0.236 | 0.144 | 0.874 |
| Macrophage | scvi_rf | 0.2 | 0.237 | 0.145 | 0.865 |
| Macrophage | scvi_rf | 0.25 | 0.223 | 0.137 | 0.807 |
| Macrophage | scvi_rf | 0.5 | 0.149 | 0.098 | 0.495 |
| Macrophage | scvi_rf | 0.75 | 0.057 | 0.046 | 0.124 |
| Macrophage | seurat | 0.0 | 0.178 | 0.128 | 0.583 |
| Macrophage | seurat | 0.05 | 0.178 | 0.128 | 0.583 |
| Macrophage | seurat | 0.1 | 0.178 | 0.128 | 0.583 |
| Macrophage | seurat | 0.15 | 0.178 | 0.128 | 0.583 |
| Macrophage | seurat | 0.2 | 0.178 | 0.128 | 0.583 |
| Macrophage | seurat | 0.25 | 0.178 | 0.128 | 0.583 |
| Macrophage | seurat | 0.5 | 0.17 | 0.121 | 0.559 |
| Macrophage | seurat | 0.75 | 0.146 | 0.111 | 0.475 |
| Microglia | scvi_knn | 0.0 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.05 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.1 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.15 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.2 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.25 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.5 | 0.0 | nan | 0.0 |
| Microglia | scvi_knn | 0.75 | 0.0 | nan | 0.0 |
| Microglia | scvi_rf | 0.0 | 0.01 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.05 | 0.01 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.1 | 0.01 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.15 | 0.009 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.2 | 0.009 | 1.0 | 0.006 |
| Microglia | scvi_rf | 0.25 | 0.006 | 1.0 | 0.004 |
| Microglia | scvi_rf | 0.5 | 0.0 | nan | 0.0 |
| Microglia | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| Microglia | seurat | 0.0 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.05 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.1 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.15 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.2 | 0.456 | 0.951 | 0.439 |
| Microglia | seurat | 0.25 | 0.456 | 0.952 | 0.439 |
| Microglia | seurat | 0.5 | 0.453 | 0.954 | 0.435 |
| Microglia | seurat | 0.75 | 0.352 | 0.964 | 0.331 |
| Neural stem cell | scvi_knn | 0.0 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.05 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.1 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.15 | 0.515 | 0.515 | 0.617 |
| Neural stem cell | scvi_knn | 0.2 | 0.516 | 0.517 | 0.617 |
| Neural stem cell | scvi_knn | 0.25 | 0.518 | 0.522 | 0.617 |
| Neural stem cell | scvi_knn | 0.5 | 0.499 | 0.608 | 0.524 |
| Neural stem cell | scvi_knn | 0.75 | 0.413 | 0.7 | 0.368 |
| Neural stem cell | scvi_rf | 0.0 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.05 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.1 | 0.386 | 0.288 | 0.748 |
| Neural stem cell | scvi_rf | 0.15 | 0.4 | 0.304 | 0.746 |
| Neural stem cell | scvi_rf | 0.2 | 0.43 | 0.346 | 0.726 |
| Neural stem cell | scvi_rf | 0.25 | 0.468 | 0.409 | 0.681 |
| Neural stem cell | scvi_rf | 0.5 | 0.39 | 0.727 | 0.335 |
| Neural stem cell | scvi_rf | 0.75 | 0.151 | 0.797 | 0.118 |
| Neural stem cell | seurat | 0.0 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.05 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.1 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.15 | 0.256 | 0.342 | 0.305 |
| Neural stem cell | seurat | 0.2 | 0.256 | 0.342 | 0.304 |
| Neural stem cell | seurat | 0.25 | 0.254 | 0.342 | 0.302 |
| Neural stem cell | seurat | 0.5 | 0.215 | 0.367 | 0.229 |
| Neural stem cell | seurat | 0.75 | 0.135 | 0.424 | 0.124 |
| OPC | scvi_knn | 0.0 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.05 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.1 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.15 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.2 | 0.262 | 0.902 | 0.218 |
| OPC | scvi_knn | 0.25 | 0.261 | 0.901 | 0.217 |
| OPC | scvi_knn | 0.5 | 0.175 | 0.849 | 0.148 |
| OPC | scvi_knn | 0.75 | 0.048 | 0.847 | 0.036 |
| OPC | scvi_rf | 0.0 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.05 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.1 | 0.06 | 0.996 | 0.044 |
| OPC | scvi_rf | 0.15 | 0.058 | 0.996 | 0.042 |
| OPC | scvi_rf | 0.2 | 0.05 | 0.994 | 0.037 |
| OPC | scvi_rf | 0.25 | 0.038 | 1.0 | 0.029 |
| OPC | scvi_rf | 0.5 | 0.0 | nan | 0.0 |
| OPC | scvi_rf | 0.75 | 0.0 | nan | 0.0 |
| OPC | seurat | 0.0 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.05 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.1 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.15 | 0.079 | 0.252 | 0.083 |
| OPC | seurat | 0.2 | 0.078 | 0.252 | 0.083 |
| OPC | seurat | 0.25 | 0.078 | 0.252 | 0.083 |
| OPC | seurat | 0.5 | 0.062 | 0.275 | 0.065 |
| OPC | seurat | 0.75 | 0.038 | 0.809 | 0.034 |

### Hippocampal Contamination

| cutoff | method | mean_spurious_per_query | mean_recall_non_hippo |
| --- | --- | --- | --- |
| 0.0 | scvi_knn | 1.093 | 0.696 |
| 0.05 | scvi_knn | 1.093 | 0.696 |
| 0.1 | scvi_knn | 1.093 | 0.696 |
| 0.15 | scvi_knn | 1.094 | 0.696 |
| 0.2 | scvi_knn | 1.094 | 0.696 |
| 0.25 | scvi_knn | 1.094 | 0.696 |
| 0.5 | scvi_knn | 1.045 | 0.65 |
| 0.75 | scvi_knn | 1.0 | 0.547 |
| 0.0 | scvi_rf | 1.045 | 0.66 |
| 0.05 | scvi_rf | 1.045 | 0.66 |
| 0.1 | scvi_rf | 1.045 | 0.66 |
| 0.15 | scvi_rf | 1.034 | 0.657 |
| 0.2 | scvi_rf | 1.0 | 0.634 |
| 0.25 | scvi_rf | 1.0 | 0.579 |
| 0.0 | seurat | 1.667 | 0.655 |
| 0.05 | seurat | 1.667 | 0.655 |
| 0.1 | seurat | 1.667 | 0.655 |
| 0.15 | seurat | 1.667 | 0.655 |
| 0.2 | seurat | 1.686 | 0.654 |
| 0.25 | seurat | 1.636 | 0.654 |
| 0.5 | seurat | 1.429 | 0.634 |
| 0.75 | seurat | 1.0 | 0.553 |

### Assay Exploration (mouse only)

| key | ref_type | query_type | EMM |
| --- | --- | --- | --- |
| global | cell_only | single-cell | 0.794 [0.790–0.798] |
| global | cell_and_nucleus | single-cell | 0.789 [0.784–0.793] |
| global | cell_only | single-nucleus | 0.923 [0.917–0.928] |
| global | cell_and_nucleus | single-nucleus | 0.918 [0.913–0.923] |
| family | cell_only | single-cell | 0.835 [0.831–0.838] |
| family | cell_and_nucleus | single-cell | 0.803 [0.799–0.806] |
| family | cell_only | single-nucleus | 0.907 [0.902–0.912] |
| family | cell_and_nucleus | single-nucleus | 0.889 [0.883–0.894] |
| class | cell_only | single-cell | 0.750 [0.746–0.754] |
| class | cell_and_nucleus | single-cell | 0.644 [0.639–0.649] |
| class | cell_only | single-nucleus | 0.876 [0.870–0.882] |
| class | cell_and_nucleus | single-nucleus | 0.667 [0.655–0.679] |
| subclass | cell_only | single-cell | 0.751 [0.747–0.755] |
| subclass | cell_and_nucleus | single-cell | 0.646 [0.641–0.651] |
| subclass | cell_only | single-nucleus | 0.838 [0.830–0.846] |
| subclass | cell_and_nucleus | single-nucleus | 0.659 [0.648–0.671] |

### Pareto-Optimal Configurations

| key | method_display | reference | subsample_ref | mean_f1 | total_duration_hrs | total_memory_gb |
| --- | --- | --- | --- | --- | --- | --- |
| subclass | Seurat | Cortical+Hipp. 10x | 100 | 0.852 | 0.102 | 0.04 |
| subclass | Seurat | Cortical+Hipp. 10x | 50 | 0.85 | 0.096 | 0.044 |
| subclass | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.761 | 0.053 | 0.02 |
| subclass | scVI RF | Cortical+Hipp. 10x | 100 | 0.738 | 0.053 | 0.02 |
| subclass | scVI kNN | Cortical+Hipp. 10x | 100 | 0.737 | 0.053 | 0.02 |
| subclass | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.701 | 0.053 | 0.02 |
| subclass | scVI kNN | Whole cortex | 100 | 0.63 | 0.053 | 0.02 |
| subclass | scVI RF | Whole cortex | 100 | 0.572 | 0.053 | 0.02 |
| subclass | scVI kNN | Motor cortex | 100 | 0.572 | 0.053 | 0.02 |
| subclass | scVI RF | Motor cortex | 100 | 0.532 | 0.053 | 0.02 |
| class | Seurat | Cortical+Hipp. 10x | 100 | 0.826 | 0.102 | 0.04 |
| class | Seurat | Cortical+Hipp. 10x | 50 | 0.815 | 0.096 | 0.044 |
| class | scVI kNN | Cortical+Hipp. 10x | 100 | 0.802 | 0.053 | 0.02 |
| class | scVI RF | Cortical+Hipp. 10x | 100 | 0.781 | 0.053 | 0.02 |
| class | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.733 | 0.053 | 0.02 |
| class | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.683 | 0.053 | 0.02 |
| class | scVI kNN | Whole cortex | 100 | 0.615 | 0.053 | 0.02 |
| class | scVI RF | Whole cortex | 100 | 0.581 | 0.053 | 0.02 |
| class | scVI kNN | Motor cortex | 100 | 0.568 | 0.053 | 0.02 |
| class | scVI RF | Motor cortex | 100 | 0.522 | 0.053 | 0.02 |
| family | Seurat | Cortical+Hipp. 10x | 500 | 0.912 | 0.173 | 0.05 |
| family | Seurat | Cortical+Hipp. 10x | 100 | 0.912 | 0.102 | 0.04 |
| family | Seurat | Cortical+Hipp. 10x | 50 | 0.907 | 0.096 | 0.044 |
| family | scVI kNN | Cortical+Hipp. 10x | 500 | 0.904 | 0.056 | 0.02 |
| family | scVI kNN | Cortical+Hipp. 10x | 100 | 0.895 | 0.053 | 0.02 |
| family | scVI RF | Cortical+Hipp. 10x | 100 | 0.891 | 0.053 | 0.02 |
| family | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.866 | 0.053 | 0.02 |
| family | scVI kNN | Motor cortex | 100 | 0.839 | 0.053 | 0.02 |
| family | scVI RF | Motor cortex | 100 | 0.802 | 0.053 | 0.02 |
| family | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.799 | 0.053 | 0.02 |
| family | scVI kNN | Whole cortex | 100 | 0.768 | 0.053 | 0.02 |
| family | scVI RF | Whole cortex | 100 | 0.742 | 0.053 | 0.02 |
| global | Seurat | Cortical+Hipp. 10x | 100 | 0.94 | 0.102 | 0.04 |
| global | Seurat | Cortical+Hipp. 10x | 50 | 0.939 | 0.096 | 0.044 |
| global | scVI kNN | Cortical+Hipp. 10x | 100 | 0.911 | 0.053 | 0.02 |
| global | scVI RF | Cortical+Hipp. 10x | 100 | 0.899 | 0.053 | 0.02 |
| global | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.878 | 0.053 | 0.02 |
| global | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.841 | 0.053 | 0.02 |
| global | scVI kNN | Motor cortex | 100 | 0.784 | 0.053 | 0.02 |
| global | scVI kNN | Whole cortex | 100 | 0.763 | 0.053 | 0.02 |
| global | scVI RF | Whole cortex | 100 | 0.755 | 0.053 | 0.02 |
| global | scVI RF | Motor cortex | 100 | 0.71 | 0.053 | 0.02 |

### Computational Time

| method | step | subsample_ref | mean_duration | mean_memory |
| --- | --- | --- | --- | --- |
| scVI RF/kNN | Query Processing | 50 | 0.018 | 0.02 |
| scVI RF/kNN | Query Processing | 100 | 0.018 | 0.02 |
| scVI RF/kNN | Query Processing | 500 | 0.018 | 0.02 |
| Seurat | Ref Processing | 50 | 0.046 | 0.044 |
| Seurat | Ref Processing | 100 | 0.052 | 0.04 |
| Seurat | Ref Processing | 500 | 0.117 | 0.05 |
| scVI RF/kNN | Prediction | 50 | 0.017 | 0.013 |
| scVI RF/kNN | Prediction | 100 | 0.017 | 0.013 |
| scVI RF/kNN | Prediction | 500 | 0.017 | 0.013 |
| scVI RF/kNN | Embedding | 50 | 0.021 | 0.016 |
| scVI RF/kNN | Embedding | 100 | 0.017 | 0.016 |
| scVI RF/kNN | Embedding | 500 | 0.02 | 0.016 |
| Seurat | Prediction | 50 | 0.018 | 0.02 |
| Seurat | Prediction | 100 | 0.019 | 0.021 |
| Seurat | Prediction | 500 | 0.023 | 0.021 |
| Seurat | Query Processing | 50 | 0.032 | 0.025 |
| Seurat | Query Processing | 100 | 0.032 | 0.025 |
| Seurat | Query Processing | 500 | 0.032 | 0.025 |


### Reference Coverage Trade-off Narrative

For scvi_knn and scvi_rf, `whole cortex` wins or ties the intersection-restricted macro at every key despite a much lower raw EMM. The apparent advantage of Cortical+Hipp 10x in the EMM table is partly a dropped-label denominator artifact. The dropped labels are not rare cortex inhabitants: Cortical+Hippocampal 10x does not annotate **OPC, Leukocyte, or Neural stem cell at family**, and additionally drops **Microglia** at class/subclass and **Pericyte / Ependymal** at subclass (full list from `assets/ref_coverage/tabulamuris-mus-musculus/zero_support_celltypes.tsv`). The corresponding labels in `whole cortex` *exist* but are predicted at F1 ≈ 0–0.02 (Microglia 0.02, OPC 0.02, both methods, all keys, see variance summary). So at family, the practical choice is "honest NaN" (Cortical+Hipp 10x) versus "near-zero false annotation" (`whole cortex`); neither reference produces usable OPC annotations from this benchmark.

### Hippocampal Contamination

Hippocampal labels (DG, CA1-ProS, CA3, Hippocampal neuron) only exist in the mouse `whole cortex` and `Cortical+Hippocampal` references; spurious hippocampal predictions in cortex-only queries are a contamination signal. Mean spurious hippo predictions per query at the **class** level alongside macro recall on **non-hippocampal** classes (averaged over all references and subsample_refs):

| cutoff | method | mean_spurious_per_query | mean_recall_non_hippo |
| --- | --- | --- | --- |
| 0.00 | scvi_knn | 125.3 | 0.696 |
| 0.00 | scvi_rf | 78.9 | 0.660 |
| 0.00 | seurat | 65.5 | 0.655 |
| 0.20 | scvi_knn | 123.6 | 0.696 |
| 0.20 | scvi_rf | 64.6 | 0.634 |
| 0.20 | seurat | 64.4 | 0.654 |
| 0.25 | scvi_knn | 123.6 | 0.696 |
| 0.25 | scvi_rf | 53.3 | 0.579 |
| 0.25 | seurat | 58.9 | 0.654 |
| 0.50 | scvi_knn | 93.3 | 0.650 |
| 0.50 | scvi_rf | N/A | 0.321 |
| 0.50 | seurat | 48.0 | 0.634 |
| 0.75 | scvi_knn | 43.6 | 0.547 |
| 0.75 | scvi_rf | N/A | 0.117 |
| 0.75 | seurat | 36.0 | 0.553 |

scvi_knn produces the most spurious hippocampal calls (~125/query) and barely changes until cutoff ≥ 0.5. scvi_rf is sharper: at cutoff=0 it has 79 spurious/query, dropping to 53 at cutoff=0.25, but non-hippo recall also collapses (0.66 → 0.58 → 0.32). seurat trades the contamination cost more gracefully but is ~1.8× slower per query than scvi (with cached reference embeddings). Given the recommendation uses scvi_rf at cutoff=0, residual hippocampal contamination is the documented baseline cost; raising cutoff above 0.20 should be avoided for scvi_rf.

### Macro F1 vs Per-Cell-Type F1 Conflict

Macro EMMs at family/class/subclass put scvi_rf and seurat within their CIs, but the variance summary tells a different story: 19 of 303 (label, key, method, reference) combinations are flagged as systematic failures, and Microglia (whole cortex / Motor Cortex Atlas references) and OPC (whole cortex reference) collapse to near-zero F1 across all three methods at class and subclass. seurat clears these failures with the Cortical+Hippocampal references (Microglia mean F1 ≥ 0.95). The macro tie is dominated by abundant types and obscures method × reference interactions that matter for rare cell types.

### Raw Per-Study Performance (family, cutoff=0, subsample_ref=500)

Per-study method spread is small (≤ 0.04) for 5 of 7 studies. The two GSE247339 cohorts (TBI, Ammon's horn / cerebral cortex) are method-sensitive: Seurat trails scVI by ~0.07–0.13 there, almost certainly because the hippocampal/Ammon's-horn samples mismatch the cortical reference taxonomy. See `comparison_plots/method_study_comparison/method_study_comparison.png`.

| study | scvi_knn | scvi_rf | seurat | range |
| --- | --- | --- | --- | --- |
| GSE247339.2 | 0.836 | 0.799 | 0.707 | 0.129 |
| GSE247339.1 | 0.776 | 0.759 | 0.695 | 0.081 |
| GSE124952 | 0.910 | 0.874 | 0.903 | 0.036 |
| GSE214244.1 | 0.915 | 0.901 | 0.882 | 0.034 |
| GSE181021.2 | 0.904 | 0.879 | 0.877 | 0.027 |
| GSE185454 | 0.952 | 0.933 | 0.952 | 0.019 |
| GSE199460.2 | 0.948 | 0.952 | 0.949 | 0.004 |

### Variance Summary

19 (label × key × method × reference) combinations meet the systematic-failure rule (mean F1 < 0.5 in ≥ 3 studies). All failures are concentrated in two cell types and two references:

| label | references with failure | methods affected | keys |
| --- | --- | --- | --- |
| Microglia | whole cortex, Motor Cortex Atlas | scvi_knn, scvi_rf, seurat | class, subclass |
| OPC | whole cortex | scvi_knn, scvi_rf, seurat | class, family, subclass |

The pattern is reference-driven, not method-driven. Note the failure list only covers references where the label *exists* but is predicted poorly. Cortical+Hippocampal 10x does not appear here because it doesn't have Microglia or OPC labels at all (see Reference Coverage Trade-off above). Reference plots: `comparison_plots/variance_summary/variance_summary/variance_dotplot_<key>.png` and `variance_scatter_<key>.png`.

### Configuration Recommendation

**Recommended taxonomy level:** **family**. At class and subclass, `whole cortex` fails systematically on Microglia (mean F1 ~0.02) and OPC (~0.02); Cortical+Hippocampal 10x does not have those labels at those levels at all. Family is the finest level where Cortical+Hippocampal 10x evaluates Microglia (it folds into a parent class there) and where the dropped-label set is smallest (3 labels: OPC, Leukocyte, Neural stem cell).

| Dimension | Recommended value | Rationale |
| --- | --- | --- |
| Taxonomy level | family | Smallest dropped-label set for Cortical+Hippocampal 10x and avoids the Microglia / OPC failure modes that `whole cortex` produces at finer levels. |
| Method | **scvi_rf** | Macro EMMs at family within CIs of seurat (scvi_rf 0.910 vs seurat 0.889), and faster query-side compute since scvi does not need per-query gene-variance/PCA computation. With reference embeddings cached, only query-side compute is operationally relevant: scvi_rf query processing ≈ 0.018 h vs seurat 0.032 h per query (~1.8× faster). Cutoff fragility is not a concern at the recommended cutoff. Harmonises with the human recommendation. |
| Reference | **Cortical+Hippocampal 10x** | Per-query macro F1 at family scvi_rf is 0.880 vs whole cortex 0.755, a 0.125 gap. `whole cortex` produces near-zero F1 for OPC, Microglia, and Leukocyte, so its higher coverage doesn't translate into useful annotations for those labels. **Cortical+Hippocampal 10x leaves OPC, Leukocyte, and Neural stem cell unannotated at family: these cells will simply not get a label.** That is the documented cost of this configuration. There is no benchmark-supported alternative reference that produces accurate annotations for OPC under this pipeline. |
| Cutoff | 0.0 | scvi_rf collapses non-hippo recall above cutoff=0.25 (0.66 → 0.58); cutoff=0 is the safe operating point. |
| Subsample_ref | 100 | EMMs at 100 vs 500 are statistically indistinguishable. |

**Raw performance for the recommended configuration** (scvi_rf, Cortical+Hippocampal 10x, cutoff=0, subsample_ref=100), from `sample_results_summary.tsv`:

| key | macro_f1_mean | macro_precision_mean | macro_recall_mean |
| --- | --- | --- | --- |
| global | 0.911 | 0.875 | 0.976 |
| family | 0.880 | 0.886 | 0.910 |
| class | 0.799 | 0.810 | 0.887 |
| subclass | 0.786 | 0.807 | 0.871 |

**Compute time for the recommended configuration** (scvi_rf, subsample_ref=100), reference embedding step skipped because cached:

| step | mean_duration (h) | mean_memory (GB) |
| --- | --- | --- |
| Query Processing | 0.018 | 0.020 |
| Embedding | 0.017 | 0.016 |
| Prediction | 0.017 | 0.013 |
| **Total** | **~0.052** | (peak per-step) |

For reference, seurat at subsample_ref=100 totals 0.103 h on the same query; scvi_rf is roughly half the per-query cost.

**Trade-off:** Cortical+Hippocampal 10x produces no annotation for OPC, Leukocyte, or Neural stem cell at family. `whole cortex` annotates them but predicts essentially every OPC and Microglia cell incorrectly (F1 ≈ 0.02). Neither outcome is fixable by changing methods within this benchmark; it is a reference-design constraint.

**Pareto note:** The recommended (scvi_rf / Cortical+Hippocampal 10x / family / subsample 100) configuration is on the family-level Pareto frontier (0.891 mean F1, 0.053 h total).


---
