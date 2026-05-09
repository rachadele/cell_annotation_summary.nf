# Cell-Type Annotation Benchmarking: Results Summary


Generated from: `/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2024-07-01/mus_musculus/100/dataset_id/SCT/gap_false/`

Bulky raw tables: see `summary_tables.md`.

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
| global | 0.0 | 0.929 | 0.943 | 0.92 |
| global | 0.05 | 0.925 | 0.93 | 0.917 |
| global | 0.1 | 0.92 | 0.913 | 0.914 |
| global | 0.15 | 0.915 | 0.893 | 0.91 |
| global | 0.2 | 0.909 | 0.868 | 0.907 |
| global | 0.25 | 0.904 | 0.84 | 0.904 |
| global | 0.5 | 0.869 | 0.622 | 0.885 |
| global | 0.75 | 0.825 | 0.341 | 0.864 |
| family | 0.0 | 0.903 | 0.91 | 0.889 |
| family | 0.05 | 0.9 | 0.893 | 0.887 |
| family | 0.1 | 0.897 | 0.873 | 0.884 |
| family | 0.15 | 0.893 | 0.85 | 0.882 |
| family | 0.2 | 0.89 | 0.825 | 0.879 |
| family | 0.25 | 0.886 | 0.795 | 0.876 |
| family | 0.5 | 0.867 | 0.599 | 0.862 |
| family | 0.75 | 0.845 | 0.365 | 0.847 |
| class | 0.0 | 0.804 | 0.817 | 0.813 |
| class | 0.05 | 0.801 | 0.794 | 0.812 |
| class | 0.1 | 0.798 | 0.769 | 0.81 |
| class | 0.15 | 0.795 | 0.741 | 0.808 |
| class | 0.2 | 0.791 | 0.712 | 0.807 |
| class | 0.25 | 0.788 | 0.68 | 0.805 |
| class | 0.5 | 0.772 | 0.503 | 0.796 |
| class | 0.75 | 0.754 | 0.325 | 0.787 |
| subclass | 0.0 | 0.795 | 0.804 | 0.809 |
| subclass | 0.05 | 0.792 | 0.78 | 0.807 |
| subclass | 0.1 | 0.789 | 0.755 | 0.806 |
| subclass | 0.15 | 0.786 | 0.727 | 0.804 |
| subclass | 0.2 | 0.783 | 0.698 | 0.803 |
| subclass | 0.25 | 0.779 | 0.667 | 0.801 |
| subclass | 0.5 | 0.763 | 0.494 | 0.793 |
| subclass | 0.75 | 0.746 | 0.323 | 0.784 |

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

### Reference Coverage Trade-off (intersection-restricted)

_Computed from `label_cutoff_summary.tsv` at cutoff=0.0, subsample_ref=500. The new pipeline writes NaN F1 where `ref_support == 0`, so per-reference macro F1 averages over different label sets. `macro_F1_intersection` is the fair comparator across references. `macro_F1_emm` is the raw model estimate kept for context._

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
| global | 100 | 0.929 [0.868–0.963] |
| global | 50 | 0.917 [0.848–0.956] |
| family | 500 | 0.901 [0.859–0.932] |
| family | 100 | 0.902 [0.860–0.932] |
| family | 50 | 0.892 [0.846–0.925] |
| class | 500 | 0.812 [0.712–0.883] |
| class | 100 | 0.812 [0.712–0.883] |
| class | 50 | 0.804 [0.701–0.877] |
| subclass | 500 | 0.803 [0.705–0.874] |
| subclass | 100 | 0.802 [0.705–0.873] |
| subclass | 50 | 0.794 [0.694–0.868] |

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

### Cutoff Selection (full cutoff sweep)

**global**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.769 | 0.755 | 0.869 | 0.0 | -0.0 |
| scvi_knn | 0.05 | 0.769 | 0.755 | 0.869 | 0.0 | -0.0 |
| scvi_knn | 0.1 | 0.769 | 0.755 | 0.869 | 0.0 | -0.0 |
| scvi_knn | 0.15 | 0.769 | 0.755 | 0.869 | 0.0 | -0.0 |
| scvi_knn | 0.2 | 0.769 | 0.755 | 0.868 | 0.0 | -0.001 |
| scvi_knn | 0.25 | 0.769 | 0.756 | 0.865 | 0.001 | -0.004 |
| scvi_knn | 0.5 | 0.712 | 0.789 | 0.701 | 0.034 | -0.168 |
| scvi_knn | 0.75 | 0.576 | 0.829 | 0.5 | 0.074 | -0.369 |
| scvi_rf | 0.0 | 0.734 | 0.708 | 0.883 | 0.0 | 0.0 |
| scvi_rf | 0.05 | 0.734 | 0.708 | 0.883 | 0.0 | 0.0 |
| scvi_rf | 0.1 | 0.734 | 0.708 | 0.883 | 0.0 | 0.0 |
| scvi_rf | 0.15 | 0.737 | 0.715 | 0.87 | 0.007 | -0.013 |
| scvi_rf | 0.2 | 0.732 | 0.741 | 0.806 | 0.033 | -0.077 |
| scvi_rf | 0.25 | 0.706 | 0.775 | 0.708 | 0.067 | -0.175 |
| scvi_rf | 0.5 | 0.414 | 0.932 | 0.319 | 0.224 | -0.564 |
| scvi_rf | 0.75 | 0.167 | 0.971 | 0.114 | 0.263 | -0.769 |
| seurat | 0.0 | 0.704 | 0.724 | 0.787 | 0.0 | -0.0 |
| seurat | 0.05 | 0.704 | 0.724 | 0.787 | 0.0 | -0.0 |
| seurat | 0.1 | 0.704 | 0.724 | 0.787 | 0.0 | -0.0 |
| seurat | 0.15 | 0.704 | 0.724 | 0.787 | 0.0 | -0.0 |
| seurat | 0.2 | 0.704 | 0.724 | 0.787 | 0.0 | -0.0 |
| seurat | 0.25 | 0.704 | 0.725 | 0.785 | 0.001 | -0.002 |
| seurat | 0.5 | 0.68 | 0.759 | 0.696 | 0.035 | -0.091 |
| seurat | 0.75 | 0.587 | 0.821 | 0.539 | 0.097 | -0.248 |

**family**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.826 | 0.863 | 0.862 | 0.0 | -0.0 |
| scvi_knn | 0.05 | 0.826 | 0.863 | 0.862 | 0.0 | -0.0 |
| scvi_knn | 0.1 | 0.826 | 0.863 | 0.862 | 0.0 | -0.0 |
| scvi_knn | 0.15 | 0.826 | 0.863 | 0.862 | 0.0 | -0.0 |
| scvi_knn | 0.2 | 0.826 | 0.863 | 0.862 | 0.0 | -0.0 |
| scvi_knn | 0.25 | 0.826 | 0.864 | 0.861 | 0.001 | -0.001 |
| scvi_knn | 0.5 | 0.793 | 0.888 | 0.783 | 0.025 | -0.079 |
| scvi_knn | 0.75 | 0.706 | 0.919 | 0.655 | 0.056 | -0.207 |
| scvi_rf | 0.0 | 0.785 | 0.838 | 0.837 | 0.0 | 0.0 |
| scvi_rf | 0.05 | 0.785 | 0.838 | 0.837 | 0.0 | 0.0 |
| scvi_rf | 0.1 | 0.785 | 0.838 | 0.837 | 0.0 | 0.0 |
| scvi_rf | 0.15 | 0.785 | 0.843 | 0.83 | 0.005 | -0.007 |
| scvi_rf | 0.2 | 0.778 | 0.863 | 0.796 | 0.025 | -0.041 |
| scvi_rf | 0.25 | 0.756 | 0.884 | 0.74 | 0.046 | -0.097 |
| scvi_rf | 0.5 | 0.492 | 0.944 | 0.408 | 0.106 | -0.429 |
| scvi_rf | 0.75 | 0.203 | 0.976 | 0.147 | 0.138 | -0.69 |
| seurat | 0.0 | 0.798 | 0.836 | 0.834 | 0.0 | 0.0 |
| seurat | 0.05 | 0.798 | 0.836 | 0.834 | 0.0 | 0.0 |
| seurat | 0.1 | 0.798 | 0.836 | 0.834 | 0.0 | 0.0 |
| seurat | 0.15 | 0.798 | 0.836 | 0.834 | 0.0 | 0.0 |
| seurat | 0.2 | 0.798 | 0.836 | 0.834 | 0.0 | 0.0 |
| seurat | 0.25 | 0.798 | 0.836 | 0.833 | 0.0 | -0.001 |
| seurat | 0.5 | 0.783 | 0.848 | 0.79 | 0.012 | -0.044 |
| seurat | 0.75 | 0.706 | 0.903 | 0.675 | 0.067 | -0.159 |

**class**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.64 | 0.78 | 0.723 | 0.0 | -0.0 |
| scvi_knn | 0.05 | 0.64 | 0.78 | 0.723 | 0.0 | -0.0 |
| scvi_knn | 0.1 | 0.64 | 0.78 | 0.723 | 0.0 | -0.0 |
| scvi_knn | 0.15 | 0.64 | 0.78 | 0.723 | 0.0 | -0.0 |
| scvi_knn | 0.2 | 0.64 | 0.78 | 0.723 | 0.0 | -0.0 |
| scvi_knn | 0.25 | 0.64 | 0.781 | 0.723 | 0.001 | -0.0 |
| scvi_knn | 0.5 | 0.605 | 0.786 | 0.668 | 0.006 | -0.055 |
| scvi_knn | 0.75 | 0.524 | 0.797 | 0.549 | 0.017 | -0.174 |
| scvi_rf | 0.0 | 0.583 | 0.779 | 0.685 | -0.0 | 0.0 |
| scvi_rf | 0.05 | 0.583 | 0.779 | 0.685 | -0.0 | 0.0 |
| scvi_rf | 0.1 | 0.583 | 0.779 | 0.685 | -0.0 | 0.0 |
| scvi_rf | 0.15 | 0.582 | 0.782 | 0.681 | 0.003 | -0.004 |
| scvi_rf | 0.2 | 0.571 | 0.787 | 0.66 | 0.008 | -0.025 |
| scvi_rf | 0.25 | 0.538 | 0.787 | 0.607 | 0.008 | -0.078 |
| scvi_rf | 0.5 | 0.336 | 0.772 | 0.324 | -0.007 | -0.361 |
| scvi_rf | 0.75 | 0.139 | 0.761 | 0.11 | -0.018 | -0.575 |
| seurat | 0.0 | 0.605 | 0.738 | 0.67 | -0.0 | 0.0 |
| seurat | 0.05 | 0.605 | 0.738 | 0.67 | -0.0 | 0.0 |
| seurat | 0.1 | 0.605 | 0.738 | 0.67 | -0.0 | 0.0 |
| seurat | 0.15 | 0.605 | 0.738 | 0.67 | -0.0 | 0.0 |
| seurat | 0.2 | 0.605 | 0.738 | 0.67 | -0.0 | 0.0 |
| seurat | 0.25 | 0.605 | 0.738 | 0.67 | -0.0 | 0.0 |
| seurat | 0.5 | 0.593 | 0.736 | 0.649 | -0.002 | -0.021 |
| seurat | 0.75 | 0.538 | 0.763 | 0.57 | 0.025 | -0.1 |

**subclass**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.651 | 0.804 | 0.697 | -0.0 | 0.0 |
| scvi_knn | 0.05 | 0.651 | 0.804 | 0.697 | -0.0 | 0.0 |
| scvi_knn | 0.1 | 0.651 | 0.804 | 0.697 | -0.0 | 0.0 |
| scvi_knn | 0.15 | 0.651 | 0.804 | 0.697 | -0.0 | 0.0 |
| scvi_knn | 0.2 | 0.651 | 0.806 | 0.697 | 0.002 | 0.0 |
| scvi_knn | 0.25 | 0.651 | 0.807 | 0.696 | 0.003 | -0.001 |
| scvi_knn | 0.5 | 0.6 | 0.816 | 0.63 | 0.012 | -0.067 |
| scvi_knn | 0.75 | 0.498 | 0.832 | 0.506 | 0.028 | -0.191 |
| scvi_rf | 0.0 | 0.593 | 0.782 | 0.66 | -0.0 | -0.0 |
| scvi_rf | 0.05 | 0.593 | 0.782 | 0.66 | -0.0 | -0.0 |
| scvi_rf | 0.1 | 0.593 | 0.782 | 0.66 | -0.0 | -0.0 |
| scvi_rf | 0.15 | 0.593 | 0.793 | 0.658 | 0.011 | -0.002 |
| scvi_rf | 0.2 | 0.584 | 0.799 | 0.64 | 0.017 | -0.02 |
| scvi_rf | 0.25 | 0.557 | 0.803 | 0.596 | 0.021 | -0.064 |
| scvi_rf | 0.5 | 0.332 | 0.809 | 0.307 | 0.027 | -0.353 |
| scvi_rf | 0.75 | 0.125 | 0.798 | 0.097 | 0.016 | -0.563 |
| seurat | 0.0 | 0.623 | 0.78 | 0.662 | -0.0 | 0.0 |
| seurat | 0.05 | 0.623 | 0.78 | 0.662 | -0.0 | 0.0 |
| seurat | 0.1 | 0.623 | 0.78 | 0.662 | -0.0 | 0.0 |
| seurat | 0.15 | 0.623 | 0.78 | 0.662 | -0.0 | 0.0 |
| seurat | 0.2 | 0.623 | 0.78 | 0.661 | -0.0 | -0.001 |
| seurat | 0.25 | 0.623 | 0.78 | 0.661 | -0.0 | -0.001 |
| seurat | 0.5 | 0.609 | 0.791 | 0.641 | 0.011 | -0.021 |
| seurat | 0.75 | 0.542 | 0.81 | 0.561 | 0.03 | -0.101 |

### Per-Cell-Type Cutoff Sensitivity (summary)

**Global — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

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

**Global — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| Neural stem cell | scvi_knn, scvi_rf, seurat |

**Family — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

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

**Family — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| Neural stem cell | scvi_knn, scvi_rf, seurat |
| OPC | scvi_knn, scvi_rf, seurat |

**Class — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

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

**Class — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| Cajal-Retzius cell | scvi_knn, scvi_rf, seurat |
| Macrophage | scvi_knn, scvi_rf, seurat |
| Microglia | scvi_knn, scvi_rf, seurat |
| Neural stem cell | scvi_knn, scvi_rf, seurat |
| OPC | scvi_knn, scvi_rf, seurat |

**Subclass — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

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

**Subclass — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| Cajal-Retzius cell | scvi_knn, scvi_rf, seurat |
| Macrophage | scvi_knn, scvi_rf, seurat |
| Microglia | scvi_knn, scvi_rf, seurat |
| Neural stem cell | scvi_knn, scvi_rf, seurat |
| OPC | scvi_knn, scvi_rf, seurat |

### Study Variance / Between-Study Heterogeneity

**global — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| global | Neural stem cell | 744 | 0.385 | 0.248 | 0.382 | 0.557 | Study variance |
| global | Neuron | 1608 | 0.712 | 0.255 | 0.639 | 0.944 | Study variance |

**family — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| family | OPC | 1488 | 0.134 | 0.186 | 0.717 | 0.115 | — |
| family | Neural stem cell | 744 | 0.385 | 0.248 | 0.382 | 0.557 | Study variance |
| family | Glutamatergic | 888 | 0.789 | 0.317 | 0.762 | 0.955 | Study variance |
| family | Astrocyte | 1536 | 0.855 | 0.202 | 0.926 | 0.839 | Study variance |

**class — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| class | OPC | 1488 | 0.134 | 0.186 | 0.717 | 0.115 | — |
| class | Microglia | 1536 | 0.155 | 0.11 | 0.971 | 0.148 | Label escape |
| class | Macrophage | 816 | 0.211 | 0.134 | 0.136 | 0.736 | Over-prediction |
| class | Neural stem cell | 744 | 0.385 | 0.248 | 0.382 | 0.557 | Study variance |
| class | Cajal-Retzius cell | 264 | 0.461 | 0.34 | 0.978 | 0.437 | Label escape; Study variance |
| class | Astrocyte | 1536 | 0.855 | 0.202 | 0.926 | 0.839 | Study variance |

**subclass — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subclass | OPC | 1488 | 0.134 | 0.186 | 0.717 | 0.115 | — |
| subclass | Microglia | 1536 | 0.155 | 0.11 | 0.971 | 0.148 | Label escape |
| subclass | Macrophage | 816 | 0.208 | 0.132 | 0.134 | 0.736 | Over-prediction |
| subclass | Neural stem cell | 744 | 0.385 | 0.248 | 0.382 | 0.557 | Study variance |
| subclass | Cajal-Retzius cell | 264 | 0.456 | 0.338 | 0.907 | 0.437 | Label escape; Study variance |
| subclass | Pericyte | 72 | 0.637 | 0.33 | 1.0 | 0.593 | Study variance |
| subclass | CA1-ProS | 96 | 0.679 | 0.062 | 0.935 | 0.571 | — |
| subclass | CA3 | 96 | 0.686 | 0.09 | 0.802 | 0.663 | — |
| subclass | Astrocyte | 1536 | 0.855 | 0.202 | 0.926 | 0.839 | Study variance |

### Failure Modes (cell-type-level, cutoff=0)

| key | label | mode | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| class | Microglia | Label escape | 0.155 | 0.971 | 0.148 |
| class | Cajal-Retzius cell | Label escape | 0.461 | 0.978 | 0.437 |
| class | Macrophage | Over-prediction | 0.211 | 0.136 | 0.736 |
| subclass | Microglia | Label escape | 0.155 | 0.971 | 0.148 |
| subclass | Cajal-Retzius cell | Label escape | 0.456 | 0.907 | 0.437 |
| subclass | Macrophage | Over-prediction | 0.208 | 0.134 | 0.736 |

### Macro F1 vs Per-Cell-Type Conflict

| key | method | per_query_macro | mean_of_label_means | delta |
| --- | --- | --- | --- | --- |
| global | scvi_knn | 0.817 | 0.726 | 0.091 |
| global | scvi_rf | 0.796 | 0.676 | 0.12 |
| global | seurat | 0.785 | 0.629 | 0.156 |
| family | scvi_knn | 0.848 | 0.754 | 0.094 |
| family | scvi_rf | 0.807 | 0.692 | 0.115 |
| family | seurat | 0.818 | 0.697 | 0.121 |
| class | scvi_knn | 0.7 | 0.575 | 0.125 |
| class | scvi_rf | 0.663 | 0.506 | 0.157 |
| class | seurat | 0.707 | 0.54 | 0.167 |
| subclass | scvi_knn | 0.7 | 0.606 | 0.094 |
| subclass | scvi_rf | 0.658 | 0.535 | 0.123 |
| subclass | seurat | 0.71 | 0.572 | 0.138 |
_Per-query macro F1 implicitly weights labels by their query abundance; mean of per-label means weights all labels equally. Disagreement on method ordering signals that one method dominates on abundant labels while another wins on rarer ones._

**Method-ordering disagreements:**
- **class**: per-query ranks ['seurat', 'scvi_knn', 'scvi_rf'] vs per-label-mean ranks ['scvi_knn', 'seurat', 'scvi_rf'].
- **subclass**: per-query ranks ['seurat', 'scvi_knn', 'scvi_rf'] vs per-label-mean ranks ['scvi_knn', 'seurat', 'scvi_rf'].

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

### F1 vs Compute Trade-off (per taxonomy level)

- **global**: 10 Pareto-optimal configs span F1 0.765–0.897 and 0.05–0.10 hours. Cheapest: **scVI RF / Cortical+Hipp. SSv4 / ss=100** (F1=0.765, 0.05 h). Best F1: **Seurat / Cortical+Hipp. 10x / ss=100** (F1=0.897, 0.10 h) — +0.132 F1 costs +0.05 h.
- **family**: 12 Pareto-optimal configs span F1 0.755–0.908 and 0.05–0.17 hours. Cheapest: **scVI RF / Whole cortex / ss=100** (F1=0.755, 0.05 h). Best F1: **Seurat / Cortical+Hipp. 10x / ss=500** (F1=0.908, 0.17 h) — +0.153 F1 costs +0.12 h.
- **class**: 10 Pareto-optimal configs span F1 0.566–0.828 and 0.05–0.10 hours. Cheapest: **scVI RF / Whole cortex / ss=100** (F1=0.566, 0.05 h). Best F1: **Seurat / Cortical+Hipp. 10x / ss=100** (F1=0.828, 0.10 h) — +0.262 F1 costs +0.05 h.
- **subclass**: 9 Pareto-optimal configs span F1 0.560–0.831 and 0.05–0.10 hours. Cheapest: **scVI RF / Whole cortex / ss=100** (F1=0.560, 0.05 h). Best F1: **Seurat / Cortical+Hipp. 10x / ss=50** (F1=0.831, 0.10 h) — +0.270 F1 costs +0.04 h.

### Computational Time

| method | step | subsample_ref | mean_duration | mean_memory |
| --- | --- | --- | --- | --- |
| scVI RF/kNN | Query Processing | 500 | 0.018 | 1.101 |
| Seurat | Ref Processing | 50 | 0.046 | 2.175 |
| Seurat | Ref Processing | 100 | 0.052 | 3.15 |
| Seurat | Ref Processing | 500 | 0.117 | 10.45 |
| scVI RF/kNN | Prediction | 50 | 0.017 | 0.746 |
| scVI RF/kNN | Prediction | 100 | 0.017 | 0.746 |
| scVI RF/kNN | Prediction | 500 | 0.017 | 0.749 |
| scVI RF/kNN | Embedding | 50 | 0.021 | 0.704 |
| scVI RF/kNN | Embedding | 100 | 0.017 | 0.72 |
| scVI RF/kNN | Embedding | 500 | 0.02 | 0.755 |
| Seurat | Prediction | 50 | 0.018 | 0.848 |
| Seurat | Prediction | 100 | 0.019 | 1.151 |
| Seurat | Prediction | 500 | 0.023 | 3.59 |
| Seurat | Query Processing | 500 | 0.032 | 0.765 |


---
