# Cell-Type Annotation Benchmarking: Results Summary


Generated from: `/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2024-07-01/homo_sapiens/50/dataset_id/SCT/gap_false/`

> *AI-generated report, 2026-05-04*

---

## homo_sapiens

**Organism:** homo_sapiens  
**Model formula:** `macro f1 ~ reference + method + cutoff + subsample ref + disease state + sex + region match + method:cutoff + reference:method`  
**Pipeline:** new (scvi_rf + scvi_knn + seurat)

### Study Cohort

| study | disease | sex | Region | Samples | Cells | Subclasses |
| --- | --- | --- | --- | --- | --- | --- |
| CMC | control, Schizophrenia | male, female | nan | 100 | 5000 | 20 |
| DevBrain | ASD, control, Williams Syndrome | male, female | nan | 16 | 800 | 20 |
| GSE144136 | Major Depressive Disorder (MDD), control | male | nan | 34 | 1571 | 12 |
| GSE157827 | Alzheimer disease, reference subject role | nan | prefrontal cortex | 21 | 1050 | 4 |
| GSE174332 | ALS, FTLD, control | male, female | primary motor cortex | 66 | 3300 | 14 |
| GSE180928.1 | control | nan | brain | 12 | 530 | 9 |
| GSE211870 | control | male | adult prefrontal cortex | 4 | 200 | 4 |
| GSE237718 | control, AD | male, female | nan | 56 | 2800 | 4 |
| Ling-2024 | Affected, Unaffected | female, male | nan | 191 | 9550 | 15 |
| Mathys-2023 | control, yes | male, female | nan | 427 | 21350 | 19 |
| MultiomeBrain | control, Bipolar Disorder, Schizophrenia | male, female | nan | 21 | 1050 | 18 |
| PTSDBrainomics | control, PTSD, MDD | male, female | nan | 19 | 950 | 20 |
| SZBDMulti-Seq | Schizophrenia, Bipolar Disorder, control | male, female | nan | 72 | 3600 | 20 |
| UCLA-ASD | ASD, control | male, female | nan | 51 | 2550 | 20 |
| Velmeshev-2019.1 | ASD, control | male, female | nan | 10 | 500 | 17 |
| Velmeshev-2019.2 | ASD, control | male, female | nan | 17 | 850 | 18 |

### Method Performance (model-adjusted marginal means)

| key | seurat | scvi_rf | scvi_knn |
| --- | --- | --- | --- |
| global | 0.974 [0.957–0.984] | 0.982 [0.970–0.989] | 0.942 [0.906–0.964] |
| family | 0.934 [0.855–0.972] | 0.948 [0.884–0.978] | 0.906 [0.801–0.959] |
| class | 0.830 [0.685–0.917] | 0.852 [0.719–0.928] | 0.791 [0.627–0.895] |
| subclass | 0.806 [0.639–0.908] | 0.827 [0.669–0.918] | 0.780 [0.601–0.893] |

### Method Pairwise Contrasts

| key | contrast | odds.ratio | p.value |
| --- | --- | --- | --- |
| global | seurat / scvi_rf | 0.704 | < 1e-300 |
| global | seurat / scvi_knn | 2.327 | < 1e-300 |
| global | scvi_rf / scvi_knn | 3.308 | < 1e-300 |
| family | seurat / scvi_rf | 0.776 | < 1e-300 |
| family | seurat / scvi_knn | 1.468 | < 1e-300 |
| family | scvi_rf / scvi_knn | 1.892 | < 1e-300 |
| class | seurat / scvi_rf | 0.85 | < 1e-300 |
| class | seurat / scvi_knn | 1.294 | < 1e-300 |
| class | scvi_rf / scvi_knn | 1.522 | < 1e-300 |
| subclass | seurat / scvi_rf | 0.873 | < 1e-300 |
| subclass | seurat / scvi_knn | 1.174 | < 1e-300 |
| subclass | scvi_rf / scvi_knn | 1.346 | < 1e-300 |

### Cutoff Sensitivity (method × cutoff EMMs)

| key | cutoff | scvi_knn | scvi_rf | seurat |
| --- | --- | --- | --- | --- |
| global | 0.0 | 0.942 | 0.982 | 0.974 |
| global | 0.05 | 0.941 | 0.978 | 0.972 |
| global | 0.1 | 0.939 | 0.975 | 0.971 |
| global | 0.15 | 0.938 | 0.97 | 0.969 |
| global | 0.2 | 0.936 | 0.965 | 0.967 |
| global | 0.25 | 0.935 | 0.959 | 0.964 |
| global | 0.5 | 0.927 | 0.91 | 0.951 |
| global | 0.75 | 0.918 | 0.815 | 0.932 |
| family | 0.0 | 0.906 | 0.948 | 0.934 |
| family | 0.05 | 0.904 | 0.942 | 0.931 |
| family | 0.1 | 0.901 | 0.934 | 0.927 |
| family | 0.15 | 0.898 | 0.926 | 0.923 |
| family | 0.2 | 0.895 | 0.917 | 0.919 |
| family | 0.25 | 0.892 | 0.907 | 0.915 |
| family | 0.5 | 0.877 | 0.839 | 0.89 |
| family | 0.75 | 0.859 | 0.736 | 0.86 |
| class | 0.0 | 0.791 | 0.852 | 0.83 |
| class | 0.05 | 0.789 | 0.842 | 0.826 |
| class | 0.1 | 0.788 | 0.831 | 0.822 |
| class | 0.15 | 0.787 | 0.82 | 0.817 |
| class | 0.2 | 0.786 | 0.809 | 0.813 |
| class | 0.25 | 0.784 | 0.797 | 0.809 |
| class | 0.5 | 0.778 | 0.728 | 0.785 |
| class | 0.75 | 0.771 | 0.646 | 0.76 |
| subclass | 0.0 | 0.78 | 0.827 | 0.806 |
| subclass | 0.05 | 0.778 | 0.816 | 0.802 |
| subclass | 0.1 | 0.776 | 0.806 | 0.798 |
| subclass | 0.15 | 0.774 | 0.794 | 0.794 |
| subclass | 0.2 | 0.772 | 0.783 | 0.79 |
| subclass | 0.25 | 0.77 | 0.77 | 0.786 |
| subclass | 0.5 | 0.76 | 0.702 | 0.763 |
| subclass | 0.75 | 0.749 | 0.623 | 0.739 |

### Reference × Method Performance

| key | ref_short | scvi_knn | scvi_rf | seurat |
| --- | --- | --- | --- | --- |
| global | Dissection A1 | 0.956 | 0.984 | 0.98 |
| global | Dissection ACC | 0.929 | 0.982 | 0.979 |
| global | Dissection AnG | 0.96 | 0.984 | 0.983 |
| global | Dissection DFC | 0.911 | 0.954 | 0.95 |
| global | Dissection S1 | 0.95 | 0.985 | 0.981 |
| global | Dissection V1 | 0.947 | 0.981 | 0.982 |
| global | Human MC SMART-seq | 0.914 | 0.974 | 0.944 |
| global | SEA-AD DLPFC | 0.936 | 0.987 | 0.979 |
| global | SEA-AD MTG | 0.952 | 0.987 | 0.979 |
| global | Single-nucleus transcriptome data … | 0.952 | 0.983 | 0.978 |
| global | Whole cortex | 0.935 | 0.985 | 0.952 |
| family | Dissection A1 | 0.933 | 0.959 | 0.957 |
| family | Dissection ACC | 0.914 | 0.958 | 0.955 |
| family | Dissection AnG | 0.937 | 0.963 | 0.959 |
| family | Dissection DFC | 0.722 | 0.854 | 0.703 |
| family | Dissection S1 | 0.929 | 0.961 | 0.957 |
| family | Dissection V1 | 0.925 | 0.954 | 0.958 |
| family | Human MC SMART-seq | 0.884 | 0.936 | 0.912 |
| family | SEA-AD DLPFC | 0.92 | 0.966 | 0.956 |
| family | SEA-AD MTG | 0.933 | 0.966 | 0.956 |
| family | Single-nucleus transcriptome data … | 0.89 | 0.913 | 0.884 |
| family | Whole cortex | 0.886 | 0.937 | 0.902 |
| class | Dissection A1 | 0.82 | 0.863 | 0.859 |
| class | Dissection ACC | 0.796 | 0.866 | 0.858 |
| class | Dissection AnG | 0.83 | 0.866 | 0.861 |
| class | Dissection DFC | 0.679 | 0.777 | 0.65 |
| class | Dissection S1 | 0.827 | 0.864 | 0.859 |
| class | Dissection V1 | 0.803 | 0.854 | 0.859 |
| class | Human MC SMART-seq | 0.699 | 0.823 | 0.745 |
| class | SEA-AD DLPFC | 0.809 | 0.882 | 0.867 |
| class | SEA-AD MTG | 0.827 | 0.878 | 0.867 |
| class | Single-nucleus transcriptome data … | 0.795 | 0.824 | 0.81 |
| class | Whole cortex | 0.775 | 0.848 | 0.819 |
| subclass | Dissection A1 | 0.81 | 0.835 | 0.832 |
| subclass | Dissection ACC | 0.784 | 0.842 | 0.834 |
| subclass | Dissection AnG | 0.818 | 0.84 | 0.837 |
| subclass | Dissection DFC | 0.672 | 0.754 | 0.632 |
| subclass | Dissection S1 | 0.809 | 0.837 | 0.831 |
| subclass | Dissection V1 | 0.792 | 0.833 | 0.832 |
| subclass | Human MC SMART-seq | 0.713 | 0.818 | 0.769 |
| subclass | SEA-AD DLPFC | 0.799 | 0.858 | 0.847 |
| subclass | SEA-AD MTG | 0.817 | 0.851 | 0.845 |
| subclass | Single-nucleus transcriptome data … | 0.782 | 0.794 | 0.776 |
| subclass | Whole cortex | 0.756 | 0.814 | 0.78 |

### Reference Ranking (mean EMM across methods and keys)

| reference | mean_emm |
| --- | --- |
| SEA-AD MTG | 0.905 |
| Dissection AnG | 0.903 |
| SEA-AD DLPFC | 0.9 |
| Dissection S1 | 0.899 |
| Dissection A1 | 0.899 |
| Dissection V1 | 0.893 |
| Dissection ACC | 0.891 |
| Whole cortex | 0.866 |
| Single-nucleus transcriptome data … | 0.865 |
| Human MC SMART-seq | 0.844 |
| Dissection DFC | 0.772 |

### Reference Coverage Trade-off (intersection-restricted)

_Computed from `label_cutoff_summary.tsv` at cutoff=0.0, subsample_ref=500. The new pipeline writes NaN F1 where `ref_support == 0`, so per-reference macro F1 averages over different label sets. `macro_F1_intersection` is the fair comparator across references; `macro_F1_emm` is the raw model estimate kept for context._

**global, scvi_knn** (intersection size: 3)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Dissection S1 | 0.95 | 3 | 0.985 | 0 |
| Dissection A1 | 0.956 | 3 | 0.984 | 0 |
| Dissection AnG | 0.96 | 3 | 0.982 | 0 |
| Dissection V1 | 0.947 | 3 | 0.982 | 0 |
| SEA-AD MTG | 0.952 | 3 | 0.98 | 0 |
| Single-nucleus transcriptome data … | 0.952 | 3 | 0.977 | 0 |
| Whole cortex | 0.935 | 3 | 0.973 | 0 |
| SEA-AD DLPFC | 0.936 | 3 | 0.971 | 0 |
| Dissection ACC | 0.929 | 3 | 0.954 | 0 |
| Human MC SMART-seq | 0.914 | 3 | 0.94 | 0 |
| Dissection DFC | 0.911 | 3 | 0.905 | 0 |

**global, scvi_rf** (intersection size: 3)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Whole cortex | 0.985 | 3 | 0.99 | 0 |
| Dissection AnG | 0.984 | 3 | 0.989 | 0 |
| Single-nucleus transcriptome data … | 0.983 | 3 | 0.989 | 0 |
| SEA-AD DLPFC | 0.987 | 3 | 0.989 | 0 |
| Dissection ACC | 0.982 | 3 | 0.988 | 0 |
| SEA-AD MTG | 0.987 | 3 | 0.988 | 0 |
| Dissection A1 | 0.984 | 3 | 0.987 | 0 |
| Dissection S1 | 0.985 | 3 | 0.987 | 0 |
| Dissection V1 | 0.981 | 3 | 0.987 | 0 |
| Human MC SMART-seq | 0.974 | 3 | 0.984 | 0 |
| Dissection DFC | 0.954 | 3 | 0.938 | 0 |

**global, seurat** (intersection size: 3)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Dissection AnG | 0.983 | 3 | 0.99 | 0 |
| Dissection S1 | 0.981 | 3 | 0.99 | 0 |
| Dissection A1 | 0.98 | 3 | 0.988 | 0 |
| Dissection V1 | 0.982 | 3 | 0.988 | 0 |
| Dissection ACC | 0.979 | 3 | 0.987 | 0 |
| SEA-AD DLPFC | 0.979 | 3 | 0.987 | 0 |
| Single-nucleus transcriptome data … | 0.978 | 3 | 0.986 | 0 |
| SEA-AD MTG | 0.979 | 3 | 0.986 | 0 |
| Dissection DFC | 0.95 | 3 | 0.969 | 0 |
| Whole cortex | 0.952 | 3 | 0.955 | 0 |
| Human MC SMART-seq | 0.944 | 3 | 0.935 | 0 |

**family, scvi_knn** (intersection size: 7)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.933 | 7 | 0.978 | 1 |
| SEA-AD DLPFC | 0.92 | 7 | 0.976 | 1 |
| Dissection S1 | 0.929 | 7 | 0.971 | 1 |
| Dissection AnG | 0.937 | 7 | 0.969 | 1 |
| Dissection A1 | 0.933 | 7 | 0.969 | 1 |
| Dissection V1 | 0.925 | 7 | 0.967 | 1 |
| Dissection ACC | 0.914 | 7 | 0.962 | 1 |
| Whole cortex | 0.886 | 8 | 0.94 | 0 |
| Single-nucleus transcriptome data … | 0.89 | 8 | 0.933 | 0 |
| Human MC SMART-seq | 0.884 | 7 | 0.918 | 1 |
| Dissection DFC | 0.722 | 7 | 0.705 | 1 |

**family, scvi_rf** (intersection size: 7)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.966 | 7 | 0.98 | 1 |
| SEA-AD MTG | 0.966 | 7 | 0.98 | 1 |
| Dissection AnG | 0.963 | 7 | 0.979 | 1 |
| Dissection S1 | 0.961 | 7 | 0.976 | 1 |
| Dissection ACC | 0.958 | 7 | 0.975 | 1 |
| Dissection A1 | 0.959 | 7 | 0.972 | 1 |
| Dissection V1 | 0.954 | 7 | 0.969 | 1 |
| Whole cortex | 0.937 | 8 | 0.958 | 0 |
| Human MC SMART-seq | 0.936 | 7 | 0.943 | 1 |
| Single-nucleus transcriptome data … | 0.913 | 8 | 0.917 | 0 |
| Dissection DFC | 0.854 | 7 | 0.851 | 1 |

**family, seurat** (intersection size: 7)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.956 | 7 | 0.98 | 1 |
| Dissection ACC | 0.955 | 7 | 0.979 | 1 |
| Dissection A1 | 0.957 | 7 | 0.979 | 1 |
| Dissection S1 | 0.957 | 7 | 0.979 | 1 |
| SEA-AD MTG | 0.956 | 7 | 0.979 | 1 |
| Dissection AnG | 0.959 | 7 | 0.978 | 1 |
| Dissection V1 | 0.958 | 7 | 0.977 | 1 |
| Human MC SMART-seq | 0.912 | 7 | 0.943 | 1 |
| Whole cortex | 0.902 | 8 | 0.932 | 0 |
| Single-nucleus transcriptome data … | 0.884 | 8 | 0.914 | 0 |
| Dissection DFC | 0.703 | 7 | 0.661 | 1 |

**class, scvi_knn** (intersection size: 11)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.827 | 14 | 0.934 | 1 |
| Dissection S1 | 0.827 | 14 | 0.93 | 1 |
| SEA-AD DLPFC | 0.809 | 14 | 0.93 | 1 |
| Dissection AnG | 0.83 | 14 | 0.929 | 1 |
| Dissection A1 | 0.82 | 14 | 0.925 | 1 |
| Dissection V1 | 0.803 | 14 | 0.922 | 1 |
| Whole cortex | 0.775 | 15 | 0.912 | 0 |
| Dissection ACC | 0.796 | 14 | 0.908 | 1 |
| Single-nucleus transcriptome data … | 0.795 | 13 | 0.905 | 2 |
| Human MC SMART-seq | 0.699 | 12 | 0.842 | 3 |
| Dissection DFC | 0.679 | 14 | 0.776 | 1 |

**class, scvi_rf** (intersection size: 11)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.882 | 14 | 0.947 | 1 |
| SEA-AD MTG | 0.878 | 14 | 0.944 | 1 |
| Dissection AnG | 0.866 | 14 | 0.938 | 1 |
| Dissection ACC | 0.866 | 14 | 0.938 | 1 |
| Dissection S1 | 0.864 | 14 | 0.935 | 1 |
| Dissection A1 | 0.863 | 14 | 0.933 | 1 |
| Whole cortex | 0.848 | 15 | 0.932 | 0 |
| Dissection V1 | 0.854 | 14 | 0.925 | 1 |
| Single-nucleus transcriptome data … | 0.824 | 13 | 0.896 | 2 |
| Human MC SMART-seq | 0.823 | 12 | 0.884 | 3 |
| Dissection DFC | 0.777 | 14 | 0.861 | 1 |

**class, seurat** (intersection size: 11)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.867 | 14 | 0.946 | 1 |
| Dissection AnG | 0.861 | 14 | 0.945 | 1 |
| Dissection ACC | 0.858 | 14 | 0.945 | 1 |
| Dissection A1 | 0.859 | 14 | 0.945 | 1 |
| Dissection S1 | 0.859 | 14 | 0.945 | 1 |
| SEA-AD DLPFC | 0.867 | 14 | 0.945 | 1 |
| Dissection V1 | 0.859 | 14 | 0.942 | 1 |
| Whole cortex | 0.819 | 15 | 0.906 | 0 |
| Single-nucleus transcriptome data … | 0.81 | 13 | 0.898 | 2 |
| Human MC SMART-seq | 0.745 | 12 | 0.826 | 3 |
| Dissection DFC | 0.65 | 14 | 0.738 | 1 |

**subclass, scvi_knn** (intersection size: 15)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.817 | 18 | 0.874 | 7 |
| SEA-AD DLPFC | 0.799 | 18 | 0.87 | 7 |
| Dissection S1 | 0.809 | 18 | 0.855 | 7 |
| Whole cortex | 0.756 | 21 | 0.852 | 0 |
| Single-nucleus transcriptome data … | 0.782 | 19 | 0.849 | 2 |
| Dissection AnG | 0.818 | 18 | 0.847 | 7 |
| Dissection A1 | 0.81 | 18 | 0.845 | 7 |
| Dissection ACC | 0.784 | 18 | 0.836 | 7 |
| Dissection V1 | 0.792 | 18 | 0.834 | 7 |
| Human MC SMART-seq | 0.713 | 17 | 0.774 | 8 |
| Dissection DFC | 0.672 | 18 | 0.699 | 7 |

**subclass, scvi_rf** (intersection size: 15)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.858 | 18 | 0.877 | 7 |
| SEA-AD MTG | 0.851 | 18 | 0.873 | 7 |
| Dissection AnG | 0.84 | 18 | 0.87 | 7 |
| Whole cortex | 0.814 | 21 | 0.863 | 0 |
| Dissection S1 | 0.837 | 18 | 0.862 | 7 |
| Dissection ACC | 0.842 | 18 | 0.851 | 7 |
| Dissection A1 | 0.835 | 18 | 0.851 | 7 |
| Dissection V1 | 0.833 | 18 | 0.849 | 7 |
| Single-nucleus transcriptome data … | 0.794 | 19 | 0.84 | 2 |
| Human MC SMART-seq | 0.818 | 17 | 0.795 | 8 |
| Dissection DFC | 0.754 | 18 | 0.759 | 7 |

**subclass, seurat** (intersection size: 15)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.845 | 18 | 0.886 | 7 |
| SEA-AD DLPFC | 0.847 | 18 | 0.885 | 7 |
| Dissection AnG | 0.837 | 18 | 0.879 | 7 |
| Dissection ACC | 0.834 | 18 | 0.879 | 7 |
| Dissection A1 | 0.832 | 18 | 0.877 | 7 |
| Dissection S1 | 0.831 | 18 | 0.875 | 7 |
| Dissection V1 | 0.832 | 18 | 0.873 | 7 |
| Single-nucleus transcriptome data … | 0.776 | 19 | 0.84 | 2 |
| Human MC SMART-seq | 0.769 | 17 | 0.838 | 8 |
| Whole cortex | 0.78 | 21 | 0.835 | 0 |
| Dissection DFC | 0.632 | 18 | 0.677 | 7 |

### Reference Subsample Size

| key | subsample_ref | EMM |
| --- | --- | --- |
| global | 500 | 0.972 [0.954–0.983] |
| global | 100 | 0.968 [0.947–0.980] |
| family | 500 | 0.930 [0.847–0.970] |
| family | 100 | 0.933 [0.852–0.971] |
| class | 500 | 0.829 [0.683–0.916] |
| class | 100 | 0.822 [0.673–0.912] |
| subclass | 500 | 0.808 [0.640–0.908] |
| subclass | 100 | 0.803 [0.633–0.906] |

### Biological Covariates

**sex**

| key | sex | EMM |
| --- | --- | --- |
| global | female | 0.972 [0.943–0.987] |
| global | male | 0.973 [0.945–0.987] |
| global | nan | 0.962 [0.947–0.973] |
| family | female | 0.923 [0.764–0.978] |
| family | male | 0.927 [0.776–0.979] |
| family | nan | 0.943 [0.907–0.966] |
| class | female | 0.809 [0.562–0.933] |
| class | male | 0.808 [0.561–0.933] |
| class | nan | 0.856 [0.784–0.907] |
| subclass | female | 0.779 [0.501–0.925] |
| subclass | male | 0.783 [0.507–0.927] |
| subclass | nan | 0.847 [0.766–0.904] |

**disease_state**

| key | disease_state | EMM |
| --- | --- | --- |
| global | control | 0.969 [0.949–0.981] |
| global | disease | 0.971 [0.952–0.982] |
| family | control | 0.928 [0.843–0.969] |
| family | disease | 0.935 [0.856–0.972] |
| class | control | 0.823 [0.674–0.913] |
| class | disease | 0.828 [0.681–0.915] |
| subclass | control | 0.808 [0.641–0.908] |
| subclass | disease | 0.803 [0.633–0.906] |

**region_match**

| key | region_match | EMM |
| --- | --- | --- |
| global | False | 0.967 [0.946–0.980] |
| global | True | 0.972 [0.954–0.983] |
| family | False | 0.914 [0.815–0.962] |
| family | True | 0.946 [0.879–0.977] |
| class | False | 0.852 [0.720–0.928] |
| class | True | 0.795 [0.633–0.897] |
| subclass | False | 0.822 [0.661–0.916] |
| subclass | True | 0.788 [0.611–0.897] |

### Reference Cell-Type Coverage

**global**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Single-nucleus transcriptome data … | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GABAergic | 700 | 700 | 616 | 700 | 700 | 700 | 500 | 500 | 700 | 700 | 700 |
| Glutamatergic | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| Non-neuron | 586 | 600 | 40 | 580 | 600 | 592 | 513 | 1234 | 600 | 600 | 1234 |

**family**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Single-nucleus transcriptome data … | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astrocyte | 100 | 100 | 10 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| GABAergic | 700 | 700 | 616 | 700 | 700 | 700 | 500 | 500 | 700 | 700 | 700 |
| Glutamatergic | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| Immune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 334 | 0 | 0 | 334 |
| Microglia | 100 | 100 | 8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| OPC | 100 | 100 | 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Oligodendrocyte | 100 | 100 | 13 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Vascular | 186 | 200 | 6 | 180 | 200 | 192 | 113 | 500 | 200 | 200 | 500 |

**class**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Single-nucleus transcriptome data … | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astrocyte | 100 | 100 | 10 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Chandelier | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 100 | 100 | 100 | 100 |
| Immune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 334 | 0 | 0 | 334 |
| L2/3-6 IT | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| LAMP5 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Microglia | 100 | 100 | 8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| OPC | 100 | 100 | 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Oligodendrocyte | 100 | 100 | 13 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| PAX6 | 100 | 100 | 66 | 100 | 100 | 100 | 100 | 0 | 100 | 100 | 100 |
| PVALB | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| SNCG | 100 | 100 | 50 | 100 | 100 | 100 | 0 | 0 | 100 | 100 | 100 |
| SST | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| VIP | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Vascular | 186 | 200 | 6 | 180 | 200 | 192 | 113 | 500 | 200 | 200 | 500 |
| deep layer non-IT | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 |

**subclass**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Single-nucleus transcriptome data … | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astrocyte | 100 | 100 | 10 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| B Cell | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 53 | 0 | 0 | 53 |
| Chandelier | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 100 | 100 | 100 | 100 |
| Endothelial | 97 | 100 | 3 | 94 | 100 | 100 | 70 | 100 | 100 | 100 | 100 |
| Erythroid | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 100 |
| L2/3-6 IT | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L5 ET | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L5/6 NP | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L6 CT | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L6b | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| LAMP5 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Macrophage | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 100 |
| Microglia | 100 | 100 | 8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Myeloid | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 81 | 0 | 0 | 81 |
| OPC | 100 | 100 | 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Oligodendrocyte | 100 | 100 | 13 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| PAX6 | 100 | 100 | 66 | 100 | 100 | 100 | 100 | 0 | 100 | 100 | 100 |
| PVALB | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Pericyte | 0 | 0 | 0 | 0 | 0 | 0 | 32 | 100 | 0 | 0 | 100 |
| SMC | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 100 |
| SNCG | 100 | 100 | 50 | 100 | 100 | 100 | 0 | 0 | 100 | 100 | 100 |
| SST | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| T Cell | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 100 |
| VIP | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| VLMC | 89 | 100 | 3 | 86 | 100 | 92 | 11 | 100 | 100 | 100 | 100 |

### Per-Cell-Type Cutoff Sensitivity

### Global

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Glutamatergic | scvi_rf | 0.985 | 0.982 | 0.938 | 0.738 |
| GABAergic | scvi_rf | 0.983 | 0.978 | 0.917 | 0.79 |
| Non-neuron | scvi_rf | 0.983 | 0.979 | 0.944 | 0.839 |
| Non-neuron | seurat | 0.983 | 0.983 | 0.971 | 0.926 |
| Glutamatergic | seurat | 0.982 | 0.982 | 0.972 | 0.946 |
| GABAergic | seurat | 0.979 | 0.979 | 0.974 | 0.944 |
| GABAergic | scvi_knn | 0.969 | 0.969 | 0.969 | 0.936 |
| Glutamatergic | scvi_knn | 0.954 | 0.953 | 0.948 | 0.887 |
| Non-neuron | scvi_knn | 0.948 | 0.949 | 0.959 | 0.938 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Glutamatergic | 0.954 | 0.887 | 0.067 |
| scvi_knn | GABAergic | 0.969 | 0.936 | 0.033 |
| scvi_knn | Non-neuron | 0.948 | 0.938 | 0.01 |
| scvi_rf | Glutamatergic | 0.985 | 0.738 | 0.247 |
| scvi_rf | GABAergic | 0.983 | 0.79 | 0.193 |
| scvi_rf | Non-neuron | 0.983 | 0.839 | 0.144 |
| seurat | Non-neuron | 0.983 | 0.926 | 0.057 |
| seurat | Glutamatergic | 0.982 | 0.946 | 0.036 |
| seurat | GABAergic | 0.979 | 0.944 | 0.035 |

### Family

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Glutamatergic | scvi_rf | 0.985 | 0.982 | 0.938 | 0.738 |
| Oligodendrocyte | scvi_knn | 0.984 | 0.984 | 0.982 | 0.97 |
| GABAergic | scvi_rf | 0.983 | 0.978 | 0.917 | 0.79 |
| Glutamatergic | seurat | 0.982 | 0.982 | 0.972 | 0.946 |
| OPC | scvi_rf | 0.979 | 0.976 | 0.942 | 0.847 |
| GABAergic | seurat | 0.979 | 0.979 | 0.974 | 0.944 |
| Astrocyte | scvi_knn | 0.976 | 0.976 | 0.972 | 0.93 |
| Oligodendrocyte | scvi_rf | 0.975 | 0.974 | 0.949 | 0.84 |
| Astrocyte | scvi_rf | 0.974 | 0.972 | 0.933 | 0.831 |
| Astrocyte | seurat | 0.97 | 0.97 | 0.932 | 0.898 |
| GABAergic | scvi_knn | 0.969 | 0.969 | 0.969 | 0.936 |
| Oligodendrocyte | seurat | 0.969 | 0.969 | 0.957 | 0.933 |
| Glutamatergic | scvi_knn | 0.954 | 0.953 | 0.948 | 0.887 |
| OPC | scvi_knn | 0.94 | 0.94 | 0.906 | 0.898 |
| OPC | seurat | 0.936 | 0.936 | 0.928 | 0.857 |
| Microglia | scvi_rf | 0.916 | 0.917 | 0.867 | 0.679 |
| Microglia | scvi_knn | 0.91 | 0.909 | 0.907 | 0.773 |
| Vascular | seurat | 0.895 | 0.895 | 0.844 | 0.698 |
| Vascular | scvi_rf | 0.894 | 0.866 | 0.65 | 0.421 |
| Microglia | seurat | 0.887 | 0.887 | 0.842 | 0.758 |
| Vascular | scvi_knn | 0.826 | 0.826 | 0.796 | 0.671 |
| Immune | scvi_knn | 0.708 | 0.708 | 0.722 | 0.662 |
| Immune | scvi_rf | 0.689 | 0.665 | 0.629 | 0.469 |
| Immune | seurat | 0.387 | 0.387 | 0.359 | 0.342 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Vascular | 0.826 | 0.671 | 0.155 |
| scvi_knn | Microglia | 0.91 | 0.773 | 0.137 |
| scvi_knn | Glutamatergic | 0.954 | 0.887 | 0.067 |
| scvi_knn | Astrocyte | 0.976 | 0.93 | 0.046 |
| scvi_knn | Immune | 0.708 | 0.662 | 0.046 |
| scvi_rf | Vascular | 0.894 | 0.421 | 0.473 |
| scvi_rf | Glutamatergic | 0.985 | 0.738 | 0.247 |
| scvi_rf | Microglia | 0.916 | 0.679 | 0.237 |
| scvi_rf | Immune | 0.689 | 0.469 | 0.22 |
| scvi_rf | GABAergic | 0.983 | 0.79 | 0.193 |
| seurat | Vascular | 0.895 | 0.698 | 0.197 |
| seurat | Microglia | 0.887 | 0.758 | 0.129 |
| seurat | OPC | 0.936 | 0.857 | 0.079 |
| seurat | Astrocyte | 0.97 | 0.898 | 0.072 |
| seurat | Immune | 0.387 | 0.342 | 0.045 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Immune | scvi_knn | 0.0 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.05 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.1 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.15 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.2 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.25 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.5 | 0.722 | 0.756 | 0.849 |
| Immune | scvi_knn | 0.75 | 0.662 | 0.848 | 0.697 |
| Immune | scvi_rf | 0.0 | 0.689 | 0.742 | 0.794 |
| Immune | scvi_rf | 0.05 | 0.689 | 0.742 | 0.794 |
| Immune | scvi_rf | 0.1 | 0.689 | 0.742 | 0.794 |
| Immune | scvi_rf | 0.15 | 0.687 | 0.741 | 0.791 |
| Immune | scvi_rf | 0.2 | 0.683 | 0.74 | 0.786 |
| Immune | scvi_rf | 0.25 | 0.665 | 0.74 | 0.765 |
| Immune | scvi_rf | 0.5 | 0.629 | 0.767 | 0.699 |
| Immune | scvi_rf | 0.75 | 0.469 | 0.952 | 0.463 |
| Immune | seurat | 0.0 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.05 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.1 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.15 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.2 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.25 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.5 | 0.359 | 0.383 | 0.448 |
| Immune | seurat | 0.75 | 0.342 | 0.492 | 0.373 |

### Class

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Chandelier | seurat | 0.987 | 0.987 | 0.988 | 0.948 |
| OPC | scvi_rf | 0.979 | 0.976 | 0.942 | 0.847 |
| Oligodendrocyte | scvi_rf | 0.975 | 0.974 | 0.949 | 0.84 |
| Astrocyte | scvi_rf | 0.974 | 0.972 | 0.933 | 0.831 |
| Oligodendrocyte | seurat | 0.969 | 0.969 | 0.957 | 0.933 |
| Astrocyte | scvi_knn | 0.969 | 0.969 | 0.969 | 0.929 |
| Chandelier | scvi_rf | 0.969 | 0.967 | 0.938 | 0.814 |
| Astrocyte | seurat | 0.969 | 0.969 | 0.932 | 0.897 |
| L2/3-6 IT | scvi_rf | 0.963 | 0.961 | 0.935 | 0.751 |
| Chandelier | scvi_knn | 0.963 | 0.963 | 0.96 | 0.957 |
| L2/3-6 IT | seurat | 0.945 | 0.945 | 0.937 | 0.916 |
| OPC | scvi_knn | 0.94 | 0.94 | 0.905 | 0.898 |
| OPC | seurat | 0.936 | 0.936 | 0.928 | 0.857 |
| PAX6 | seurat | 0.933 | 0.933 | 0.934 | 0.906 |
| Oligodendrocyte | scvi_knn | 0.929 | 0.929 | 0.955 | 0.957 |
| PVALB | seurat | 0.926 | 0.926 | 0.925 | 0.892 |
| PVALB | scvi_knn | 0.926 | 0.926 | 0.929 | 0.893 |
| VIP | scvi_rf | 0.921 | 0.919 | 0.874 | 0.743 |
| Microglia | scvi_rf | 0.916 | 0.917 | 0.867 | 0.679 |
| PVALB | scvi_rf | 0.914 | 0.912 | 0.878 | 0.743 |
| VIP | seurat | 0.913 | 0.913 | 0.92 | 0.878 |
| Microglia | scvi_knn | 0.909 | 0.909 | 0.907 | 0.773 |
| VIP | scvi_knn | 0.907 | 0.907 | 0.912 | 0.894 |
| SST | scvi_rf | 0.899 | 0.899 | 0.875 | 0.752 |
| SST | scvi_knn | 0.895 | 0.895 | 0.906 | 0.891 |
| Vascular | scvi_rf | 0.893 | 0.866 | 0.65 | 0.421 |
| PAX6 | scvi_rf | 0.892 | 0.892 | 0.792 | 0.612 |
| SST | seurat | 0.889 | 0.889 | 0.888 | 0.866 |
| L2/3-6 IT | scvi_knn | 0.888 | 0.888 | 0.923 | 0.879 |
| Vascular | seurat | 0.888 | 0.888 | 0.841 | 0.697 |
| PAX6 | scvi_knn | 0.887 | 0.887 | 0.884 | 0.789 |
| Microglia | seurat | 0.886 | 0.886 | 0.841 | 0.758 |
| LAMP5 | seurat | 0.858 | 0.858 | 0.871 | 0.836 |
| deep layer non-IT | seurat | 0.857 | 0.857 | 0.856 | 0.827 |
| LAMP5 | scvi_rf | 0.857 | 0.855 | 0.817 | 0.702 |
| deep layer non-IT | scvi_rf | 0.854 | 0.855 | 0.82 | 0.65 |
| LAMP5 | scvi_knn | 0.839 | 0.839 | 0.84 | 0.812 |
| Vascular | scvi_knn | 0.82 | 0.82 | 0.795 | 0.671 |
| deep layer non-IT | scvi_knn | 0.758 | 0.758 | 0.822 | 0.784 |
| SNCG | seurat | 0.753 | 0.753 | 0.765 | 0.673 |
| SNCG | scvi_knn | 0.738 | 0.738 | 0.739 | 0.671 |
| SNCG | scvi_rf | 0.727 | 0.721 | 0.638 | 0.469 |
| Immune | scvi_knn | 0.702 | 0.702 | 0.721 | 0.662 |
| Immune | scvi_rf | 0.687 | 0.665 | 0.629 | 0.469 |
| Immune | seurat | 0.386 | 0.386 | 0.359 | 0.342 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Vascular | 0.82 | 0.671 | 0.149 |
| scvi_knn | Microglia | 0.909 | 0.773 | 0.136 |
| scvi_knn | PAX6 | 0.887 | 0.789 | 0.098 |
| scvi_knn | SNCG | 0.738 | 0.671 | 0.067 |
| scvi_knn | OPC | 0.94 | 0.898 | 0.042 |
| scvi_rf | Vascular | 0.893 | 0.421 | 0.472 |
| scvi_rf | PAX6 | 0.892 | 0.612 | 0.28 |
| scvi_rf | SNCG | 0.727 | 0.469 | 0.258 |
| scvi_rf | Microglia | 0.916 | 0.679 | 0.237 |
| scvi_rf | Immune | 0.687 | 0.469 | 0.218 |
| seurat | Vascular | 0.888 | 0.697 | 0.191 |
| seurat | Microglia | 0.886 | 0.758 | 0.128 |
| seurat | SNCG | 0.753 | 0.673 | 0.08 |
| seurat | OPC | 0.936 | 0.857 | 0.079 |
| seurat | Astrocyte | 0.969 | 0.897 | 0.072 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Immune | scvi_knn | 0.0 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.05 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.1 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.15 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.2 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.25 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.5 | 0.721 | 0.755 | 0.849 |
| Immune | scvi_knn | 0.75 | 0.662 | 0.848 | 0.697 |
| Immune | scvi_rf | 0.0 | 0.687 | 0.739 | 0.794 |
| Immune | scvi_rf | 0.05 | 0.687 | 0.739 | 0.794 |
| Immune | scvi_rf | 0.1 | 0.687 | 0.739 | 0.794 |
| Immune | scvi_rf | 0.15 | 0.685 | 0.739 | 0.791 |
| Immune | scvi_rf | 0.2 | 0.682 | 0.738 | 0.786 |
| Immune | scvi_rf | 0.25 | 0.665 | 0.74 | 0.765 |
| Immune | scvi_rf | 0.5 | 0.629 | 0.767 | 0.699 |
| Immune | scvi_rf | 0.75 | 0.469 | 0.952 | 0.463 |
| Immune | seurat | 0.0 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.05 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.1 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.15 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.2 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.25 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.5 | 0.359 | 0.377 | 0.448 |
| Immune | seurat | 0.75 | 0.342 | 0.492 | 0.373 |

### Subclass

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Chandelier | seurat | 0.987 | 0.987 | 0.988 | 0.948 |
| OPC | scvi_rf | 0.979 | 0.976 | 0.942 | 0.847 |
| Oligodendrocyte | scvi_rf | 0.975 | 0.974 | 0.949 | 0.84 |
| Astrocyte | scvi_rf | 0.974 | 0.972 | 0.933 | 0.831 |
| Oligodendrocyte | seurat | 0.969 | 0.969 | 0.957 | 0.933 |
| Astrocyte | scvi_knn | 0.969 | 0.969 | 0.969 | 0.929 |
| Astrocyte | seurat | 0.969 | 0.969 | 0.932 | 0.897 |
| Chandelier | scvi_rf | 0.967 | 0.966 | 0.938 | 0.814 |
| Chandelier | scvi_knn | 0.962 | 0.962 | 0.96 | 0.956 |
| L2/3-6 IT | scvi_rf | 0.962 | 0.961 | 0.935 | 0.751 |
| L2/3-6 IT | seurat | 0.945 | 0.945 | 0.936 | 0.916 |
| OPC | scvi_knn | 0.94 | 0.94 | 0.905 | 0.898 |
| OPC | seurat | 0.936 | 0.936 | 0.928 | 0.857 |
| PAX6 | seurat | 0.933 | 0.933 | 0.934 | 0.906 |
| Oligodendrocyte | scvi_knn | 0.929 | 0.929 | 0.955 | 0.957 |
| PVALB | seurat | 0.926 | 0.926 | 0.925 | 0.892 |
| PVALB | scvi_knn | 0.926 | 0.926 | 0.929 | 0.893 |
| VIP | scvi_rf | 0.921 | 0.919 | 0.874 | 0.743 |
| Microglia | scvi_rf | 0.916 | 0.917 | 0.867 | 0.679 |
| PVALB | scvi_rf | 0.914 | 0.912 | 0.878 | 0.743 |
| VIP | seurat | 0.913 | 0.913 | 0.92 | 0.878 |
| Microglia | scvi_knn | 0.909 | 0.909 | 0.907 | 0.773 |
| VIP | scvi_knn | 0.907 | 0.907 | 0.912 | 0.894 |
| L6b | seurat | 0.903 | 0.903 | 0.898 | 0.866 |
| SST | scvi_rf | 0.899 | 0.899 | 0.875 | 0.752 |
| SST | scvi_knn | 0.895 | 0.895 | 0.906 | 0.891 |
| PAX6 | scvi_rf | 0.892 | 0.892 | 0.792 | 0.612 |
| T Cell | scvi_rf | 0.891 | 0.891 | 0.881 | 0.721 |
| SST | seurat | 0.889 | 0.889 | 0.888 | 0.866 |
| PAX6 | scvi_knn | 0.887 | 0.887 | 0.884 | 0.789 |
| L2/3-6 IT | scvi_knn | 0.887 | 0.887 | 0.923 | 0.879 |
| Microglia | seurat | 0.886 | 0.886 | 0.841 | 0.758 |
| L6 CT | seurat | 0.886 | 0.886 | 0.875 | 0.823 |
| T Cell | scvi_knn | 0.881 | 0.881 | 0.881 | 0.881 |
| L6 CT | scvi_knn | 0.877 | 0.877 | 0.88 | 0.804 |
| SMC | scvi_rf | 0.862 | 0.846 | 0.667 | 0.394 |
| LAMP5 | seurat | 0.857 | 0.857 | 0.871 | 0.836 |
| LAMP5 | scvi_rf | 0.856 | 0.855 | 0.817 | 0.702 |
| L6b | scvi_rf | 0.843 | 0.842 | 0.789 | 0.592 |
| L6 CT | scvi_rf | 0.839 | 0.838 | 0.763 | 0.567 |
| LAMP5 | scvi_knn | 0.837 | 0.837 | 0.839 | 0.812 |
| L6b | scvi_knn | 0.833 | 0.833 | 0.838 | 0.735 |
| L5/6 NP | seurat | 0.816 | 0.816 | 0.817 | 0.807 |
| L5/6 NP | scvi_knn | 0.811 | 0.811 | 0.822 | 0.808 |
| L5/6 NP | scvi_rf | 0.804 | 0.802 | 0.801 | 0.766 |
| Endothelial | scvi_rf | 0.772 | 0.758 | 0.636 | 0.466 |
| VLMC | seurat | 0.761 | 0.762 | 0.771 | 0.649 |
| Pericyte | scvi_rf | 0.761 | 0.72 | 0.314 | 0.088 |
| SMC | scvi_knn | 0.76 | 0.762 | 0.744 | 0.589 |
| SNCG | seurat | 0.753 | 0.753 | 0.765 | 0.673 |
| Pericyte | scvi_knn | 0.747 | 0.747 | 0.61 | 0.359 |
| SNCG | scvi_knn | 0.738 | 0.738 | 0.739 | 0.671 |
| SNCG | scvi_rf | 0.727 | 0.721 | 0.638 | 0.469 |
| Endothelial | seurat | 0.727 | 0.727 | 0.696 | 0.606 |
| Endothelial | scvi_knn | 0.703 | 0.703 | 0.686 | 0.638 |
| Pericyte | seurat | 0.693 | 0.693 | 0.697 | 0.581 |
| VLMC | scvi_rf | 0.65 | 0.626 | 0.293 | 0.14 |
| SMC | seurat | 0.627 | 0.627 | 0.705 | 0.48 |
| VLMC | scvi_knn | 0.598 | 0.598 | 0.552 | 0.407 |
| T Cell | seurat | 0.45 | 0.45 | 0.441 | 0.422 |
| L5 ET | seurat | 0.418 | 0.417 | 0.419 | 0.375 |
| L5 ET | scvi_knn | 0.408 | 0.408 | 0.424 | 0.351 |
| L5 ET | scvi_rf | 0.38 | 0.376 | 0.393 | 0.287 |

**Most cutoff-sensitive cell types (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Pericyte | 0.747 | 0.359 | 0.388 |
| scvi_knn | VLMC | 0.598 | 0.407 | 0.191 |
| scvi_knn | SMC | 0.76 | 0.589 | 0.171 |
| scvi_knn | Microglia | 0.909 | 0.773 | 0.136 |
| scvi_knn | PAX6 | 0.887 | 0.789 | 0.098 |
| scvi_rf | Pericyte | 0.761 | 0.088 | 0.673 |
| scvi_rf | VLMC | 0.65 | 0.14 | 0.51 |
| scvi_rf | SMC | 0.862 | 0.394 | 0.468 |
| scvi_rf | Endothelial | 0.772 | 0.466 | 0.306 |
| scvi_rf | PAX6 | 0.892 | 0.612 | 0.28 |
| seurat | SMC | 0.627 | 0.48 | 0.147 |
| seurat | Microglia | 0.886 | 0.758 | 0.128 |
| seurat | Endothelial | 0.727 | 0.606 | 0.121 |
| seurat | VLMC | 0.761 | 0.649 | 0.112 |
| seurat | Pericyte | 0.693 | 0.581 | 0.112 |

**Low-F1 cell types at cutoff=0 (F1 < 0.5), precision/recall across all cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| L5 ET | scvi_knn | 0.0 | 0.408 | 0.964 | 0.391 |
| L5 ET | scvi_knn | 0.05 | 0.408 | 0.964 | 0.391 |
| L5 ET | scvi_knn | 0.1 | 0.408 | 0.964 | 0.391 |
| L5 ET | scvi_knn | 0.15 | 0.408 | 0.964 | 0.391 |
| L5 ET | scvi_knn | 0.2 | 0.408 | 0.964 | 0.391 |
| L5 ET | scvi_knn | 0.25 | 0.408 | 0.964 | 0.39 |
| L5 ET | scvi_knn | 0.5 | 0.424 | 0.97 | 0.412 |
| L5 ET | scvi_knn | 0.75 | 0.351 | 0.967 | 0.342 |
| L5 ET | scvi_rf | 0.0 | 0.38 | 0.949 | 0.369 |
| L5 ET | scvi_rf | 0.05 | 0.38 | 0.949 | 0.369 |
| L5 ET | scvi_rf | 0.1 | 0.38 | 0.949 | 0.369 |
| L5 ET | scvi_rf | 0.15 | 0.38 | 0.949 | 0.369 |
| L5 ET | scvi_rf | 0.2 | 0.38 | 0.951 | 0.368 |
| L5 ET | scvi_rf | 0.25 | 0.376 | 0.954 | 0.365 |
| L5 ET | scvi_rf | 0.5 | 0.393 | 0.975 | 0.385 |
| L5 ET | scvi_rf | 0.75 | 0.287 | 0.99 | 0.278 |
| L5 ET | seurat | 0.0 | 0.418 | 0.961 | 0.402 |
| L5 ET | seurat | 0.05 | 0.418 | 0.961 | 0.402 |
| L5 ET | seurat | 0.1 | 0.418 | 0.961 | 0.402 |
| L5 ET | seurat | 0.15 | 0.418 | 0.961 | 0.402 |
| L5 ET | seurat | 0.2 | 0.418 | 0.961 | 0.402 |
| L5 ET | seurat | 0.25 | 0.417 | 0.961 | 0.402 |
| L5 ET | seurat | 0.5 | 0.419 | 0.961 | 0.406 |
| L5 ET | seurat | 0.75 | 0.375 | 0.955 | 0.364 |
| T Cell | scvi_knn | 0.0 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.05 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.1 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.15 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.2 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.25 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.5 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_knn | 0.75 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_rf | 0.0 | 0.891 | 1.0 | 0.886 |
| T Cell | scvi_rf | 0.05 | 0.891 | 1.0 | 0.886 |
| T Cell | scvi_rf | 0.1 | 0.891 | 1.0 | 0.886 |
| T Cell | scvi_rf | 0.15 | 0.891 | 1.0 | 0.886 |
| T Cell | scvi_rf | 0.2 | 0.891 | 1.0 | 0.886 |
| T Cell | scvi_rf | 0.25 | 0.891 | 1.0 | 0.886 |
| T Cell | scvi_rf | 0.5 | 0.881 | 1.0 | 0.877 |
| T Cell | scvi_rf | 0.75 | 0.721 | 1.0 | 0.71 |
| T Cell | seurat | 0.0 | 0.45 | 1.0 | 0.448 |
| T Cell | seurat | 0.05 | 0.45 | 1.0 | 0.448 |
| T Cell | seurat | 0.1 | 0.45 | 1.0 | 0.448 |
| T Cell | seurat | 0.15 | 0.45 | 1.0 | 0.448 |
| T Cell | seurat | 0.2 | 0.45 | 1.0 | 0.448 |
| T Cell | seurat | 0.25 | 0.45 | 1.0 | 0.448 |
| T Cell | seurat | 0.5 | 0.441 | 1.0 | 0.438 |
| T Cell | seurat | 0.75 | 0.422 | 1.0 | 0.42 |


### Reference Coverage Trade-off Narrative

At subclass with scvi_rf, SEA-AD DLPFC tops the intersection (0.877) but silently drops 7 labels: B Cell, Erythroid, Macrophage, Myeloid, SMC, T Cell, Pericyte. `whole cortex` trails by only 0.014 on the intersection (0.863) and annotates all 21 subclasses. The apparent raw-EMM gap (0.858 vs 0.814 = 0.044) is therefore mostly the NaN-skip denominator artifact rather than a true accuracy gap. For queries that may contain peripheral immune or vascular subtypes, `whole cortex` is the safer choice. The same pattern holds at class (intersection gap ≤ 0.015, 1 label dropped) and family.

### Macro F1 vs Per-Cell-Type F1 Conflict

scvi_rf wins macro EMM at every key (subclass 0.827 vs seurat 0.806 vs scvi_knn 0.780), but the win comes from abundant types (Glutamatergic, GABAergic, Non-neuron) and collapses sharply at cutoffs ≥ 0.5: Pericyte 0.761 → 0.088, VLMC 0.650 → 0.140, SMC 0.862 → 0.394 (subclass, F1(0) → F1(0.75)). seurat trades a few macro-F1 points for far flatter cutoff curves and a higher floor on rare vascular subtypes. scvi_knn is the most cutoff-stable but its macro-F1 ceiling is below the other two.

### Raw Per-Study Performance (subclass, cutoff=0, subsample_ref=500)

Method spread is small for most studies (≤ 0.04). The largest method differences appear in two AD/control cohorts: GSE157827 (range 0.058) and GSE237718 (range 0.043). See `comparison_plots/method_study_comparison/method_study_comparison.png`.

| study | scvi_knn | scvi_rf | seurat | range |
| --- | --- | --- | --- | --- |
| GSE157827 | 0.872 | 0.888 | 0.830 | 0.058 |
| GSE237718 | 0.977 | 0.986 | 0.944 | 0.043 |
| GSE180928.1 | 0.600 | 0.591 | 0.628 | 0.037 |
| GSE144136 | 0.607 | 0.598 | 0.585 | 0.022 |
| Ling-2024 | 0.889 | 0.906 | 0.911 | 0.021 |
| GSE174332 | 0.775 | 0.787 | 0.767 | 0.020 |
| Velmeshev-2019.2 | 0.941 | 0.952 | 0.933 | 0.019 |
| MultiomeBrain | 0.875 | 0.890 | 0.879 | 0.015 |
| SZBDMulti-Seq | 0.916 | 0.931 | 0.923 | 0.014 |
| UCLA-ASD | 0.862 | 0.870 | 0.876 | 0.014 |
| Mathys-2023 | 0.935 | 0.948 | 0.935 | 0.013 |
| GSE211870 | 0.970 | 0.975 | 0.965 | 0.010 |
| DevBrain | 0.882 | 0.892 | 0.890 | 0.009 |
| CMC | 0.890 | 0.899 | 0.893 | 0.009 |
| Velmeshev-2019.1 | 0.963 | 0.958 | 0.956 | 0.007 |
| PTSDBrainomics | 0.929 | 0.927 | 0.931 | 0.004 |

### Configuration Recommendation

**Recommended taxonomy level:** **subclass**. Only L5 ET fails systematically across all methods (mean F1 ≈ 0.4, near-perfect precision but recall ~0.40, a labelling/granularity mismatch rather than contamination). Vascular subtypes Pericyte/VLMC/SMC are usable at cutoff=0 (0.69–0.86 with scvi_rf) but collapse cleanly into Vascular at family if a stricter floor is required. Class merges Pericyte/VLMC/SMC into Vascular but does not rescue L5 ET (it sits in deep-layer non-IT). Recommend subclass. L5 ET will be a documented low-F1 label in the output, and class is a reasonable fall-back if that is unacceptable.

| Dimension | Recommended value | Rationale |
| --- | --- | --- |
| Taxonomy level | subclass | Only L5 ET fails systematically; vascular subtypes recoverable at cutoff=0. |
| Method | **scvi_rf** | Highest macro EMM at every key (subclass 0.827 vs seurat 0.806, p < 1e-300) and faster query-side compute, since scvi does not need per-query gene-variance/PCA computation while seurat does. With reference embeddings cached, only query-side compute is operationally relevant: scvi_rf query processing ≈ 0.018 h vs seurat 0.032 h per query. Cutoff fragility (Pericyte/VLMC/SMC drop sharply above 0.5) is a non-issue at the recommended cutoff=0. |
| Reference | **`whole cortex`** | Wins on coverage breadth (21 subclasses, 0 unannotatable) at a 0.022 sample-level / 0.014 intersection macro-F1 cost vs the top narrow ref (SEA-AD DLPFC). Narrow refs drop B Cell, Erythroid, Macrophage, Myeloid, SMC, T Cell, Pericyte at subclass: 7 labels that cannot be silently dropped from typical brain queries. If a downstream user is certain those labels are absent, SEA-AD DLPFC at subclass is a defensible swap (raw 0.926 vs 0.904). |
| Cutoff | 0.0 | Cutoff fragility for vascular subtypes only matters at ≥ 0.5; at cutoff=0 scvi_rf is at its peak. |
| Subsample_ref | 500 | EMMs at 500 vs 100 are within CIs (subclass 0.808 vs 0.803). |

**Raw performance for the recommended configuration** (scvi_rf, `whole cortex`, cutoff=0, subsample_ref=500), from `sample_results_summary.tsv`:

| key | macro_f1_mean | macro_precision_mean | macro_recall_mean |
| --- | --- | --- | --- |
| global | 0.990 | 0.991 | 0.991 |
| family | 0.963 | 0.991 | 0.960 |
| class | 0.929 | 0.980 | 0.926 |
| subclass | 0.904 | 0.979 | 0.901 |

For comparison, scvi_rf @ SEA-AD DLPFC reaches subclass macro F1 = 0.926 (best of any reference) but evaluates only 18 of 21 subclasses; the 7 missing labels (B Cell, Erythroid, Macrophage, Myeloid, SMC, T Cell, Pericyte) inflate the per-query macro by removing the hardest cases.

**Trade-off:** Choosing `whole cortex` over SEA-AD DLPFC sacrifices ~0.022 sample-level macro F1 (and ~0.014 on the intersection) but covers 7 additional rare/peripheral subtypes that narrow refs silently drop.

**Pareto note:** Human results do not include a Pareto-optimal configuration table (no `comptime_plots/`); recommendation is based on performance and stability alone.


---
