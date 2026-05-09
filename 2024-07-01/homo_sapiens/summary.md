# Cell-Type Annotation Benchmarking: Results Summary


Generated from: `/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2024-07-01/homo_sapiens/50/dataset_id/SCT/gap_false/`

Bulky raw tables: see `summary_tables.md`.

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
| global | 0.979 [nan–nan] | 0.986 [nan–nan] | 0.947 [nan–nan] |
| family | 0.885 [0.839–0.919] | 0.912 [0.875–0.939] | 0.830 [0.768–0.878] |
| class | 0.881 [0.837–0.915] | 0.907 [0.871–0.933] | 0.849 [0.796–0.890] |
| subclass | 0.867 [0.811–0.908] | 0.892 [0.845–0.926] | 0.847 [0.784–0.893] |

### Method Pairwise Contrasts

| key | contrast | odds.ratio | p.value |
| --- | --- | --- | --- |
| global | seurat / scvi_rf | 0.671 | < 1e-300 |
| global | seurat / scvi_knn | 2.589 | < 1e-300 |
| global | scvi_rf / scvi_knn | 3.86 | < 1e-300 |
| family | seurat / scvi_rf | 0.745 | < 1e-300 |
| family | seurat / scvi_knn | 1.579 | < 1e-300 |
| family | scvi_rf / scvi_knn | 2.12 | < 1e-300 |
| class | seurat / scvi_rf | 0.764 | < 1e-300 |
| class | seurat / scvi_knn | 1.323 | < 1e-300 |
| class | scvi_rf / scvi_knn | 1.733 | < 1e-300 |
| subclass | seurat / scvi_rf | 0.788 | < 1e-300 |
| subclass | seurat / scvi_knn | 1.178 | < 1e-300 |
| subclass | scvi_rf / scvi_knn | 1.494 | < 1e-300 |

### Cutoff Sensitivity (method × cutoff EMMs)

| key | cutoff | scvi_knn | scvi_rf | seurat |
| --- | --- | --- | --- | --- |
| global | 0.0 | 0.947 | 0.986 | 0.979 |
| global | 0.05 | 0.945 | 0.982 | 0.977 |
| global | 0.1 | 0.942 | 0.979 | 0.976 |
| global | 0.15 | 0.94 | 0.974 | 0.974 |
| global | 0.2 | 0.937 | 0.968 | 0.972 |
| global | 0.25 | 0.935 | 0.961 | 0.97 |
| global | 0.5 | 0.921 | 0.898 | 0.959 |
| global | 0.75 | 0.903 | 0.76 | 0.943 |
| family | 0.0 | 0.83 | 0.912 | 0.885 |
| family | 0.05 | 0.823 | 0.898 | 0.879 |
| family | 0.1 | 0.817 | 0.883 | 0.873 |
| family | 0.15 | 0.81 | 0.865 | 0.866 |
| family | 0.2 | 0.802 | 0.845 | 0.859 |
| family | 0.25 | 0.795 | 0.823 | 0.852 |
| family | 0.5 | 0.755 | 0.677 | 0.812 |
| family | 0.75 | 0.709 | 0.485 | 0.764 |
| class | 0.0 | 0.849 | 0.907 | 0.881 |
| class | 0.05 | 0.847 | 0.898 | 0.879 |
| class | 0.1 | 0.845 | 0.888 | 0.876 |
| class | 0.15 | 0.843 | 0.877 | 0.874 |
| class | 0.2 | 0.84 | 0.865 | 0.871 |
| class | 0.25 | 0.838 | 0.853 | 0.868 |
| class | 0.5 | 0.827 | 0.775 | 0.854 |
| class | 0.75 | 0.816 | 0.672 | 0.839 |
| subclass | 0.0 | 0.847 | 0.892 | 0.867 |
| subclass | 0.05 | 0.844 | 0.882 | 0.864 |
| subclass | 0.1 | 0.841 | 0.872 | 0.862 |
| subclass | 0.15 | 0.838 | 0.86 | 0.859 |
| subclass | 0.2 | 0.835 | 0.848 | 0.857 |
| subclass | 0.25 | 0.833 | 0.835 | 0.854 |
| subclass | 0.5 | 0.818 | 0.756 | 0.841 |
| subclass | 0.75 | 0.802 | 0.656 | 0.826 |

### Reference × Method Performance

| key | ref_short | scvi_knn | scvi_rf | seurat |
| --- | --- | --- | --- | --- |
| global | Dissection A1 | 0.961 | 0.988 | 0.984 |
| global | Dissection ACC | 0.936 | 0.985 | 0.982 |
| global | Dissection AnG | 0.963 | 0.988 | 0.985 |
| global | Dissection DFC | 0.93 | 0.968 | 0.962 |
| global | Dissection S1 | 0.953 | 0.989 | 0.984 |
| global | Dissection V1 | 0.949 | 0.985 | 0.985 |
| global | Human MC SMART-seq | 0.918 | 0.973 | 0.959 |
| global | SEA-AD DLPFC | 0.94 | 0.99 | 0.983 |
| global | SEA-AD MTG | 0.956 | 0.99 | 0.982 |
| global | Single-nucleus transcriptome data … | 0.953 | 0.986 | 0.981 |
| global | Whole cortex | 0.94 | 0.988 | 0.958 |
| family | Dissection A1 | 0.879 | 0.931 | 0.923 |
| family | Dissection ACC | 0.843 | 0.926 | 0.919 |
| family | Dissection AnG | 0.881 | 0.934 | 0.926 |
| family | Dissection DFC | 0.593 | 0.778 | 0.592 |
| family | Dissection S1 | 0.866 | 0.936 | 0.922 |
| family | Dissection V1 | 0.857 | 0.922 | 0.925 |
| family | Human MC SMART-seq | 0.785 | 0.867 | 0.86 |
| family | SEA-AD DLPFC | 0.849 | 0.944 | 0.921 |
| family | SEA-AD MTG | 0.874 | 0.944 | 0.921 |
| family | Single-nucleus transcriptome data … | 0.809 | 0.865 | 0.805 |
| family | Whole cortex | 0.794 | 0.895 | 0.822 |
| class | Dissection A1 | 0.873 | 0.916 | 0.902 |
| class | Dissection ACC | 0.851 | 0.915 | 0.903 |
| class | Dissection AnG | 0.878 | 0.918 | 0.904 |
| class | Dissection DFC | 0.772 | 0.855 | 0.766 |
| class | Dissection S1 | 0.877 | 0.917 | 0.903 |
| class | Dissection V1 | 0.852 | 0.907 | 0.903 |
| class | Human MC SMART-seq | 0.771 | 0.875 | 0.824 |
| class | SEA-AD DLPFC | 0.861 | 0.929 | 0.909 |
| class | SEA-AD MTG | 0.878 | 0.927 | 0.909 |
| class | Single-nucleus transcriptome data … | 0.853 | 0.89 | 0.87 |
| class | Whole cortex | 0.836 | 0.904 | 0.842 |
| subclass | Dissection A1 | 0.872 | 0.899 | 0.885 |
| subclass | Dissection ACC | 0.849 | 0.9 | 0.888 |
| subclass | Dissection AnG | 0.875 | 0.902 | 0.89 |
| subclass | Dissection DFC | 0.773 | 0.84 | 0.752 |
| subclass | Dissection S1 | 0.869 | 0.9 | 0.884 |
| subclass | Dissection V1 | 0.85 | 0.896 | 0.885 |
| subclass | Human MC SMART-seq | 0.787 | 0.873 | 0.844 |
| subclass | SEA-AD DLPFC | 0.857 | 0.916 | 0.897 |
| subclass | SEA-AD MTG | 0.875 | 0.911 | 0.895 |
| subclass | Single-nucleus transcriptome data … | 0.849 | 0.874 | 0.846 |
| subclass | Whole cortex | 0.827 | 0.883 | 0.817 |

### Reference Coverage Trade-off (intersection-restricted)

_Computed from `label_cutoff_summary.tsv` at cutoff=0.0, subsample_ref=500. The new pipeline writes NaN F1 where `ref_support == 0`, so per-reference macro F1 averages over different label sets. `macro_F1_intersection` is the fair comparator across references. `macro_F1_emm` is the raw model estimate kept for context._

**global, scvi_knn** (intersection size: 3)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Dissection S1 | 0.953 | 3 | 0.985 | 0 |
| Dissection A1 | 0.961 | 3 | 0.984 | 0 |
| Dissection AnG | 0.963 | 3 | 0.982 | 0 |
| Dissection V1 | 0.949 | 3 | 0.982 | 0 |
| SEA-AD MTG | 0.956 | 3 | 0.98 | 0 |
| Single-nucleus transcriptome data … | 0.953 | 3 | 0.977 | 0 |
| Whole cortex | 0.94 | 3 | 0.973 | 0 |
| SEA-AD DLPFC | 0.94 | 3 | 0.971 | 0 |
| Dissection ACC | 0.936 | 3 | 0.954 | 0 |
| Human MC SMART-seq | 0.918 | 3 | 0.94 | 0 |
| Dissection DFC | 0.93 | 3 | 0.906 | 0 |

**global, scvi_rf** (intersection size: 3)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Dissection AnG | 0.988 | 3 | 0.99 | 0 |
| SEA-AD DLPFC | 0.99 | 3 | 0.99 | 0 |
| Whole cortex | 0.988 | 3 | 0.99 | 0 |
| Dissection ACC | 0.985 | 3 | 0.989 | 0 |
| Single-nucleus transcriptome data … | 0.986 | 3 | 0.989 | 0 |
| SEA-AD MTG | 0.99 | 3 | 0.989 | 0 |
| Dissection S1 | 0.989 | 3 | 0.988 | 0 |
| Dissection V1 | 0.985 | 3 | 0.988 | 0 |
| Dissection A1 | 0.988 | 3 | 0.987 | 0 |
| Human MC SMART-seq | 0.973 | 3 | 0.984 | 0 |
| Dissection DFC | 0.968 | 3 | 0.939 | 0 |

**global, seurat** (intersection size: 3)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Dissection AnG | 0.985 | 3 | 0.99 | 0 |
| Dissection S1 | 0.984 | 3 | 0.99 | 0 |
| Dissection A1 | 0.984 | 3 | 0.988 | 0 |
| Dissection V1 | 0.985 | 3 | 0.988 | 0 |
| Dissection ACC | 0.982 | 3 | 0.987 | 0 |
| SEA-AD DLPFC | 0.983 | 3 | 0.987 | 0 |
| SEA-AD MTG | 0.982 | 3 | 0.987 | 0 |
| Single-nucleus transcriptome data … | 0.981 | 3 | 0.986 | 0 |
| Dissection DFC | 0.962 | 3 | 0.969 | 0 |
| Whole cortex | 0.958 | 3 | 0.955 | 0 |
| Human MC SMART-seq | 0.959 | 3 | 0.935 | 0 |

**family, scvi_knn** (intersection size: 7)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.874 | 7 | 0.978 | 1 |
| SEA-AD DLPFC | 0.849 | 7 | 0.976 | 1 |
| Dissection S1 | 0.866 | 7 | 0.972 | 1 |
| Dissection AnG | 0.881 | 7 | 0.97 | 1 |
| Dissection A1 | 0.879 | 7 | 0.969 | 1 |
| Dissection V1 | 0.857 | 7 | 0.967 | 1 |
| Dissection ACC | 0.843 | 7 | 0.962 | 1 |
| Whole cortex | 0.794 | 8 | 0.94 | 0 |
| Single-nucleus transcriptome data … | 0.809 | 8 | 0.933 | 0 |
| Human MC SMART-seq | 0.785 | 7 | 0.918 | 1 |
| Dissection DFC | 0.593 | 7 | 0.706 | 1 |

**family, scvi_rf** (intersection size: 7)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.944 | 7 | 0.981 | 1 |
| SEA-AD MTG | 0.944 | 7 | 0.981 | 1 |
| Dissection AnG | 0.934 | 7 | 0.98 | 1 |
| Dissection S1 | 0.936 | 7 | 0.977 | 1 |
| Dissection ACC | 0.926 | 7 | 0.976 | 1 |
| Dissection A1 | 0.931 | 7 | 0.973 | 1 |
| Dissection V1 | 0.922 | 7 | 0.97 | 1 |
| Whole cortex | 0.895 | 8 | 0.959 | 0 |
| Human MC SMART-seq | 0.867 | 7 | 0.943 | 1 |
| Single-nucleus transcriptome data … | 0.865 | 8 | 0.918 | 0 |
| Dissection DFC | 0.778 | 7 | 0.852 | 1 |

**family, seurat** (intersection size: 7)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| Dissection A1 | 0.923 | 7 | 0.98 | 1 |
| Dissection S1 | 0.922 | 7 | 0.98 | 1 |
| SEA-AD DLPFC | 0.921 | 7 | 0.98 | 1 |
| SEA-AD MTG | 0.921 | 7 | 0.98 | 1 |
| Dissection ACC | 0.919 | 7 | 0.979 | 1 |
| Dissection AnG | 0.926 | 7 | 0.978 | 1 |
| Dissection V1 | 0.925 | 7 | 0.978 | 1 |
| Human MC SMART-seq | 0.86 | 7 | 0.944 | 1 |
| Whole cortex | 0.822 | 8 | 0.933 | 0 |
| Single-nucleus transcriptome data … | 0.805 | 8 | 0.915 | 0 |
| Dissection DFC | 0.592 | 7 | 0.662 | 1 |

**class, scvi_knn** (intersection size: 11)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.878 | 14 | 0.934 | 1 |
| Dissection S1 | 0.877 | 14 | 0.931 | 1 |
| SEA-AD DLPFC | 0.861 | 14 | 0.931 | 1 |
| Dissection AnG | 0.878 | 14 | 0.929 | 1 |
| Dissection A1 | 0.873 | 14 | 0.925 | 1 |
| Dissection V1 | 0.852 | 14 | 0.922 | 1 |
| Whole cortex | 0.836 | 15 | 0.913 | 0 |
| Dissection ACC | 0.851 | 14 | 0.908 | 1 |
| Single-nucleus transcriptome data … | 0.853 | 13 | 0.906 | 2 |
| Human MC SMART-seq | 0.771 | 12 | 0.843 | 3 |
| Dissection DFC | 0.772 | 14 | 0.777 | 1 |

**class, scvi_rf** (intersection size: 11)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.929 | 14 | 0.948 | 1 |
| SEA-AD MTG | 0.927 | 14 | 0.945 | 1 |
| Dissection AnG | 0.918 | 14 | 0.939 | 1 |
| Dissection ACC | 0.915 | 14 | 0.938 | 1 |
| Dissection S1 | 0.917 | 14 | 0.936 | 1 |
| Dissection A1 | 0.916 | 14 | 0.934 | 1 |
| Whole cortex | 0.904 | 15 | 0.933 | 0 |
| Dissection V1 | 0.907 | 14 | 0.926 | 1 |
| Single-nucleus transcriptome data … | 0.89 | 13 | 0.896 | 2 |
| Human MC SMART-seq | 0.875 | 12 | 0.884 | 3 |
| Dissection DFC | 0.855 | 14 | 0.861 | 1 |

**class, seurat** (intersection size: 11)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.909 | 14 | 0.947 | 1 |
| Dissection AnG | 0.904 | 14 | 0.946 | 1 |
| Dissection A1 | 0.902 | 14 | 0.946 | 1 |
| Dissection S1 | 0.903 | 14 | 0.946 | 1 |
| Dissection ACC | 0.903 | 14 | 0.945 | 1 |
| SEA-AD DLPFC | 0.909 | 14 | 0.945 | 1 |
| Dissection V1 | 0.903 | 14 | 0.942 | 1 |
| Whole cortex | 0.842 | 15 | 0.907 | 0 |
| Single-nucleus transcriptome data … | 0.87 | 13 | 0.898 | 2 |
| Human MC SMART-seq | 0.824 | 12 | 0.827 | 3 |
| Dissection DFC | 0.766 | 14 | 0.738 | 1 |

**subclass, scvi_knn** (intersection size: 15)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.875 | 18 | 0.875 | 7 |
| SEA-AD DLPFC | 0.857 | 18 | 0.871 | 7 |
| Dissection S1 | 0.869 | 18 | 0.855 | 7 |
| Whole cortex | 0.827 | 21 | 0.852 | 0 |
| Single-nucleus transcriptome data … | 0.849 | 19 | 0.849 | 2 |
| Dissection AnG | 0.875 | 18 | 0.847 | 7 |
| Dissection A1 | 0.872 | 18 | 0.846 | 7 |
| Dissection ACC | 0.849 | 18 | 0.837 | 7 |
| Dissection V1 | 0.85 | 18 | 0.834 | 7 |
| Human MC SMART-seq | 0.787 | 17 | 0.775 | 8 |
| Dissection DFC | 0.773 | 18 | 0.699 | 7 |

**subclass, scvi_rf** (intersection size: 15)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD DLPFC | 0.916 | 18 | 0.877 | 7 |
| SEA-AD MTG | 0.911 | 18 | 0.873 | 7 |
| Dissection AnG | 0.902 | 18 | 0.871 | 7 |
| Dissection S1 | 0.9 | 18 | 0.863 | 7 |
| Whole cortex | 0.883 | 21 | 0.863 | 0 |
| Dissection ACC | 0.9 | 18 | 0.851 | 7 |
| Dissection A1 | 0.899 | 18 | 0.851 | 7 |
| Dissection V1 | 0.896 | 18 | 0.849 | 7 |
| Single-nucleus transcriptome data … | 0.874 | 19 | 0.84 | 2 |
| Human MC SMART-seq | 0.873 | 17 | 0.795 | 8 |
| Dissection DFC | 0.84 | 18 | 0.759 | 7 |

**subclass, seurat** (intersection size: 15)

| reference | macro_F1_emm | n_labels_evaluated | macro_F1_intersection | n_unannotatable |
| --- | --- | --- | --- | --- |
| SEA-AD MTG | 0.895 | 18 | 0.886 | 7 |
| SEA-AD DLPFC | 0.897 | 18 | 0.885 | 7 |
| Dissection AnG | 0.89 | 18 | 0.879 | 7 |
| Dissection ACC | 0.888 | 18 | 0.879 | 7 |
| Dissection A1 | 0.885 | 18 | 0.877 | 7 |
| Dissection S1 | 0.884 | 18 | 0.875 | 7 |
| Dissection V1 | 0.885 | 18 | 0.873 | 7 |
| Single-nucleus transcriptome data … | 0.846 | 19 | 0.841 | 2 |
| Human MC SMART-seq | 0.844 | 17 | 0.838 | 8 |
| Whole cortex | 0.817 | 21 | 0.835 | 0 |
| Dissection DFC | 0.752 | 18 | 0.677 | 7 |

### Reference Subsample Size

| key | subsample_ref | EMM |
| --- | --- | --- |
| global | 500 | 0.975 [nan–nan] |
| global | 100 | 0.966 [nan–nan] |
| global | 50 | 0.961 [nan–nan] |
| family | 500 | 0.880 [0.832–0.915] |
| family | 100 | 0.870 [0.819–0.908] |
| family | 50 | 0.867 [0.816–0.906] |
| class | 500 | 0.881 [0.837–0.914] |
| class | 100 | 0.868 [0.821–0.905] |
| class | 50 | 0.850 [0.798–0.891] |
| subclass | 500 | 0.869 [0.815–0.910] |
| subclass | 100 | 0.858 [0.800–0.902] |
| subclass | 50 | 0.845 [0.782–0.892] |

### Biological Covariates

**sex**

| key | sex | EMM |
| --- | --- | --- |
| global | female | 0.973 [0.959–0.982] |
| global | male | 0.974 [0.961–0.983] |
| global | nan | 0.977 [nan–nan] |
| family | female | 0.876 [nan–nan] |
| family | male | 0.880 [nan–nan] |
| family | nan | 0.883 [0.565–0.978] |
| class | female | 0.892 [0.856–0.920] |
| class | male | 0.892 [0.855–0.920] |
| class | nan | 0.856 [0.706–0.936] |
| subclass | female | 0.885 [0.839–0.918] |
| subclass | male | 0.887 [0.842–0.920] |
| subclass | nan | 0.832 [0.638–0.933] |

**disease_state**

| key | disease_state | EMM |
| --- | --- | --- |
| global | control | 0.974 [nan–nan] |
| global | disease | 0.975 [nan–nan] |
| family | control | 0.878 [0.829–0.914] |
| family | disease | 0.882 [0.834–0.917] |
| class | control | 0.878 [0.833–0.912] |
| class | disease | 0.884 [0.841–0.916] |
| subclass | control | 0.868 [0.813–0.909] |
| subclass | disease | 0.871 [0.817–0.911] |

**region_match**

| key | region_match | EMM |
| --- | --- | --- |
| global | False | 0.973 [nan–nan] |
| global | True | 0.976 [nan–nan] |
| family | False | 0.853 [0.797–0.895] |
| family | True | 0.902 [0.862–0.932] |
| class | False | 0.901 [0.863–0.929] |
| class | True | 0.858 [0.807–0.897] |
| subclass | False | 0.881 [0.830–0.918] |
| subclass | True | 0.857 [0.798–0.901] |

### Cutoff Selection (full cutoff sweep)

**global**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.95 | 0.951 | 0.962 | -0.0 | 0.0 |
| scvi_knn | 0.05 | 0.95 | 0.951 | 0.962 | -0.0 | 0.0 |
| scvi_knn | 0.1 | 0.95 | 0.951 | 0.962 | -0.0 | 0.0 |
| scvi_knn | 0.15 | 0.95 | 0.951 | 0.962 | -0.0 | 0.0 |
| scvi_knn | 0.2 | 0.951 | 0.953 | 0.962 | 0.002 | 0.0 |
| scvi_knn | 0.25 | 0.957 | 0.958 | 0.967 | 0.007 | 0.005 |
| scvi_knn | 0.5 | 0.946 | 0.968 | 0.939 | 0.017 | -0.023 |
| scvi_knn | 0.75 | 0.884 | 0.986 | 0.836 | 0.035 | -0.126 |
| scvi_rf | 0.0 | 0.983 | 0.985 | 0.986 | 0.0 | -0.0 |
| scvi_rf | 0.05 | 0.983 | 0.985 | 0.986 | 0.0 | -0.0 |
| scvi_rf | 0.1 | 0.983 | 0.985 | 0.986 | 0.0 | -0.0 |
| scvi_rf | 0.15 | 0.983 | 0.985 | 0.986 | 0.0 | -0.0 |
| scvi_rf | 0.2 | 0.981 | 0.986 | 0.981 | 0.001 | -0.005 |
| scvi_rf | 0.25 | 0.98 | 0.99 | 0.977 | 0.005 | -0.009 |
| scvi_rf | 0.5 | 0.916 | 0.996 | 0.872 | 0.011 | -0.114 |
| scvi_rf | 0.75 | 0.7 | 0.998 | 0.605 | 0.013 | -0.381 |
| seurat | 0.0 | 0.983 | 0.985 | 0.986 | 0.0 | 0.0 |
| seurat | 0.05 | 0.983 | 0.985 | 0.986 | 0.0 | 0.0 |
| seurat | 0.1 | 0.983 | 0.985 | 0.986 | 0.0 | 0.0 |
| seurat | 0.15 | 0.983 | 0.985 | 0.986 | 0.0 | 0.0 |
| seurat | 0.2 | 0.982 | 0.984 | 0.985 | -0.001 | -0.001 |
| seurat | 0.25 | 0.981 | 0.983 | 0.985 | -0.002 | -0.001 |
| seurat | 0.5 | 0.977 | 0.986 | 0.975 | 0.001 | -0.011 |
| seurat | 0.75 | 0.945 | 0.99 | 0.92 | 0.005 | -0.066 |

**family**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.933 | 0.978 | 0.934 | 0.0 | 0.0 |
| scvi_knn | 0.05 | 0.933 | 0.978 | 0.934 | 0.0 | 0.0 |
| scvi_knn | 0.1 | 0.933 | 0.978 | 0.934 | 0.0 | 0.0 |
| scvi_knn | 0.15 | 0.933 | 0.978 | 0.934 | 0.0 | 0.0 |
| scvi_knn | 0.2 | 0.933 | 0.978 | 0.933 | 0.0 | -0.001 |
| scvi_knn | 0.25 | 0.932 | 0.978 | 0.934 | 0.0 | 0.0 |
| scvi_knn | 0.5 | 0.917 | 0.983 | 0.912 | 0.005 | -0.022 |
| scvi_knn | 0.75 | 0.844 | 0.991 | 0.82 | 0.013 | -0.114 |
| scvi_rf | 0.0 | 0.954 | 0.981 | 0.957 | 0.0 | 0.0 |
| scvi_rf | 0.05 | 0.954 | 0.981 | 0.957 | 0.0 | 0.0 |
| scvi_rf | 0.1 | 0.954 | 0.981 | 0.957 | 0.0 | 0.0 |
| scvi_rf | 0.15 | 0.954 | 0.981 | 0.957 | 0.0 | 0.0 |
| scvi_rf | 0.2 | 0.951 | 0.982 | 0.952 | 0.001 | -0.005 |
| scvi_rf | 0.25 | 0.946 | 0.984 | 0.945 | 0.003 | -0.012 |
| scvi_rf | 0.5 | 0.867 | 0.991 | 0.842 | 0.01 | -0.115 |
| scvi_rf | 0.75 | 0.667 | 0.996 | 0.615 | 0.015 | -0.342 |
| seurat | 0.0 | 0.939 | 0.972 | 0.945 | -0.0 | 0.0 |
| seurat | 0.05 | 0.939 | 0.972 | 0.945 | -0.0 | 0.0 |
| seurat | 0.1 | 0.939 | 0.972 | 0.945 | -0.0 | 0.0 |
| seurat | 0.15 | 0.939 | 0.972 | 0.945 | -0.0 | 0.0 |
| seurat | 0.2 | 0.94 | 0.972 | 0.945 | -0.0 | 0.0 |
| seurat | 0.25 | 0.932 | 0.967 | 0.938 | -0.005 | -0.007 |
| seurat | 0.5 | 0.917 | 0.967 | 0.92 | -0.005 | -0.025 |
| seurat | 0.75 | 0.865 | 0.97 | 0.855 | -0.002 | -0.09 |

**class**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.873 | 0.927 | 0.9 | 0.0 | 0.0 |
| scvi_knn | 0.05 | 0.873 | 0.927 | 0.9 | 0.0 | 0.0 |
| scvi_knn | 0.1 | 0.873 | 0.927 | 0.9 | 0.0 | 0.0 |
| scvi_knn | 0.15 | 0.873 | 0.927 | 0.9 | 0.0 | 0.0 |
| scvi_knn | 0.2 | 0.879 | 0.93 | 0.903 | 0.003 | 0.003 |
| scvi_knn | 0.25 | 0.883 | 0.937 | 0.903 | 0.01 | 0.003 |
| scvi_knn | 0.5 | 0.876 | 0.944 | 0.89 | 0.017 | -0.01 |
| scvi_knn | 0.75 | 0.826 | 0.968 | 0.815 | 0.041 | -0.085 |
| scvi_rf | 0.0 | 0.907 | 0.958 | 0.916 | -0.0 | 0.0 |
| scvi_rf | 0.05 | 0.907 | 0.958 | 0.916 | -0.0 | 0.0 |
| scvi_rf | 0.1 | 0.907 | 0.958 | 0.916 | -0.0 | 0.0 |
| scvi_rf | 0.15 | 0.907 | 0.958 | 0.916 | -0.0 | 0.0 |
| scvi_rf | 0.2 | 0.91 | 0.961 | 0.918 | 0.003 | 0.002 |
| scvi_rf | 0.25 | 0.906 | 0.965 | 0.91 | 0.007 | -0.006 |
| scvi_rf | 0.5 | 0.833 | 0.98 | 0.818 | 0.022 | -0.098 |
| scvi_rf | 0.75 | 0.644 | 0.99 | 0.609 | 0.032 | -0.307 |
| seurat | 0.0 | 0.894 | 0.949 | 0.909 | -0.0 | 0.0 |
| seurat | 0.05 | 0.894 | 0.949 | 0.909 | -0.0 | 0.0 |
| seurat | 0.1 | 0.894 | 0.949 | 0.909 | -0.0 | 0.0 |
| seurat | 0.15 | 0.894 | 0.949 | 0.909 | -0.0 | 0.0 |
| seurat | 0.2 | 0.898 | 0.952 | 0.912 | 0.003 | 0.003 |
| seurat | 0.25 | 0.903 | 0.951 | 0.915 | 0.002 | 0.006 |
| seurat | 0.5 | 0.894 | 0.952 | 0.905 | 0.003 | -0.004 |
| seurat | 0.75 | 0.852 | 0.96 | 0.852 | 0.011 | -0.057 |

**subclass**

| method | cutoff | F1 | precision | recall | ΔPrecision_vs_0 | ΔRecall_vs_0 |
| --- | --- | --- | --- | --- | --- | --- |
| scvi_knn | 0.0 | 0.83 | 0.942 | 0.839 | 0.0 | -0.0 |
| scvi_knn | 0.05 | 0.83 | 0.942 | 0.839 | 0.0 | -0.0 |
| scvi_knn | 0.1 | 0.83 | 0.942 | 0.839 | 0.0 | -0.0 |
| scvi_knn | 0.15 | 0.83 | 0.942 | 0.839 | 0.0 | -0.0 |
| scvi_knn | 0.2 | 0.83 | 0.941 | 0.84 | -0.001 | 0.001 |
| scvi_knn | 0.25 | 0.833 | 0.945 | 0.842 | 0.003 | 0.003 |
| scvi_knn | 0.5 | 0.824 | 0.954 | 0.829 | 0.012 | -0.01 |
| scvi_knn | 0.75 | 0.762 | 0.963 | 0.754 | 0.021 | -0.085 |
| scvi_rf | 0.0 | 0.847 | 0.953 | 0.854 | -0.0 | -0.0 |
| scvi_rf | 0.05 | 0.847 | 0.953 | 0.854 | -0.0 | -0.0 |
| scvi_rf | 0.1 | 0.847 | 0.953 | 0.854 | -0.0 | -0.0 |
| scvi_rf | 0.15 | 0.847 | 0.954 | 0.854 | 0.001 | -0.0 |
| scvi_rf | 0.2 | 0.846 | 0.953 | 0.854 | -0.0 | -0.0 |
| scvi_rf | 0.25 | 0.844 | 0.956 | 0.849 | 0.003 | -0.005 |
| scvi_rf | 0.5 | 0.759 | 0.955 | 0.748 | 0.002 | -0.106 |
| scvi_rf | 0.75 | 0.582 | 0.958 | 0.555 | 0.005 | -0.299 |
| seurat | 0.0 | 0.844 | 0.953 | 0.854 | 0.0 | 0.0 |
| seurat | 0.05 | 0.844 | 0.953 | 0.854 | 0.0 | 0.0 |
| seurat | 0.1 | 0.844 | 0.953 | 0.854 | 0.0 | 0.0 |
| seurat | 0.15 | 0.844 | 0.953 | 0.854 | 0.0 | 0.0 |
| seurat | 0.2 | 0.848 | 0.955 | 0.858 | 0.002 | 0.004 |
| seurat | 0.25 | 0.851 | 0.954 | 0.86 | 0.001 | 0.006 |
| seurat | 0.5 | 0.844 | 0.96 | 0.852 | 0.007 | -0.002 |
| seurat | 0.75 | 0.803 | 0.966 | 0.803 | 0.013 | -0.051 |

### Per-Cell-Type Cutoff Sensitivity (summary)

**Global — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Glutamatergic | 0.944 | 0.796 | 0.148 |
| scvi_knn | GABAergic | 0.967 | 0.924 | 0.043 |
| scvi_knn | Non-neuron | 0.94 | 0.931 | 0.009 |
| scvi_rf | Glutamatergic | 0.984 | 0.578 | 0.406 |
| scvi_rf | GABAergic | 0.98 | 0.728 | 0.252 |
| scvi_rf | Non-neuron | 0.985 | 0.795 | 0.19 |
| seurat | Glutamatergic | 0.984 | 0.941 | 0.043 |
| seurat | Non-neuron | 0.985 | 0.948 | 0.037 |
| seurat | GABAergic | 0.98 | 0.945 | 0.035 |

**Family — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Vascular | 0.838 | 0.673 | 0.165 |
| scvi_knn | Microglia | 0.912 | 0.755 | 0.157 |
| scvi_knn | Glutamatergic | 0.944 | 0.796 | 0.148 |
| scvi_knn | Immune | 0.714 | 0.646 | 0.068 |
| scvi_knn | Astrocyte | 0.975 | 0.924 | 0.051 |
| scvi_rf | Vascular | 0.9 | 0.408 | 0.492 |
| scvi_rf | Glutamatergic | 0.984 | 0.578 | 0.406 |
| scvi_rf | Microglia | 0.922 | 0.614 | 0.308 |
| scvi_rf | Immune | 0.698 | 0.409 | 0.289 |
| scvi_rf | GABAergic | 0.98 | 0.728 | 0.252 |
| seurat | Vascular | 0.903 | 0.7 | 0.203 |
| seurat | Immune | 0.467 | 0.334 | 0.133 |
| seurat | Microglia | 0.899 | 0.795 | 0.104 |
| seurat | OPC | 0.945 | 0.874 | 0.071 |
| seurat | Glutamatergic | 0.984 | 0.941 | 0.043 |

**Family — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| Immune | scvi_knn, scvi_rf, seurat |

**Class — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Microglia | 0.912 | 0.755 | 0.157 |
| scvi_knn | Vascular | 0.83 | 0.673 | 0.157 |
| scvi_knn | PAX6 | 0.886 | 0.791 | 0.095 |
| scvi_knn | L2/3-6 IT | 0.848 | 0.777 | 0.071 |
| scvi_knn | SNCG | 0.732 | 0.669 | 0.063 |
| scvi_rf | Vascular | 0.899 | 0.408 | 0.491 |
| scvi_rf | L2/3-6 IT | 0.959 | 0.575 | 0.384 |
| scvi_rf | PAX6 | 0.889 | 0.57 | 0.319 |
| scvi_rf | Microglia | 0.922 | 0.614 | 0.308 |
| scvi_rf | SNCG | 0.72 | 0.43 | 0.29 |
| seurat | Vascular | 0.898 | 0.7 | 0.198 |
| seurat | Immune | 0.466 | 0.334 | 0.132 |
| seurat | Microglia | 0.898 | 0.795 | 0.103 |
| seurat | OPC | 0.945 | 0.874 | 0.071 |
| seurat | Astrocyte | 0.974 | 0.936 | 0.038 |

**Class — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| Immune | scvi_knn, scvi_rf, seurat |

**Subclass — most cutoff-sensitive (F1(0) → F1(0.75) drop):**

| method | label | F1(0.0) | F1(0.75) | Drop |
| --- | --- | --- | --- | --- |
| scvi_knn | Pericyte | 0.752 | 0.368 | 0.384 |
| scvi_knn | SMC | 0.738 | 0.514 | 0.224 |
| scvi_knn | VLMC | 0.619 | 0.455 | 0.164 |
| scvi_knn | Microglia | 0.912 | 0.755 | 0.157 |
| scvi_knn | L6b | 0.817 | 0.693 | 0.124 |
| scvi_rf | Pericyte | 0.726 | 0.086 | 0.64 |
| scvi_rf | VLMC | 0.662 | 0.114 | 0.548 |
| scvi_rf | SMC | 0.855 | 0.309 | 0.546 |
| scvi_rf | L2/3-6 IT | 0.958 | 0.575 | 0.383 |
| scvi_rf | L6 CT | 0.836 | 0.495 | 0.341 |
| seurat | SMC | 0.703 | 0.465 | 0.238 |
| seurat | T Cell | 0.588 | 0.422 | 0.166 |
| seurat | Endothelial | 0.722 | 0.598 | 0.124 |
| seurat | Pericyte | 0.672 | 0.562 | 0.11 |
| seurat | Microglia | 0.898 | 0.795 | 0.103 |

**Subclass — labels with F1 < 0.5 at cutoff=0:**

| label | methods |
| --- | --- |
| L5 ET | scvi_knn, scvi_rf, seurat |

### Study Variance / Between-Study Heterogeneity

**family — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| family | Immune | 1281 | 0.626 | 0.345 | 0.706 | 0.73 | Study variance |
| family | Vascular | 9513 | 0.88 | 0.231 | 0.987 | 0.877 | Study variance |

**class — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| class | Immune | 1281 | 0.621 | 0.344 | 0.691 | 0.73 | Study variance |
| class | SNCG | 4473 | 0.723 | 0.366 | 0.831 | 0.77 | Study variance |
| class | deep layer non-IT | 16527 | 0.79 | 0.23 | 0.798 | 0.908 | Study variance |
| class | LAMP5 | 13566 | 0.847 | 0.301 | 0.989 | 0.826 | Study variance |
| class | Vascular | 9513 | 0.876 | 0.234 | 0.98 | 0.877 | Study variance |
| class | SST | 13839 | 0.889 | 0.256 | 0.939 | 0.909 | Study variance |
| class | PAX6 | 2310 | 0.892 | 0.241 | 0.933 | 0.926 | Study variance |
| class | VIP | 15309 | 0.896 | 0.218 | 0.956 | 0.904 | Study variance |

**subclass — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subclass | L5 ET | 3297 | 0.404 | 0.457 | 0.957 | 0.388 | Label escape; Study variance |
| subclass | VLMC | 798 | 0.681 | 0.259 | 0.755 | 0.761 | Study variance |
| subclass | Pericyte | 2373 | 0.717 | 0.353 | 0.954 | 0.727 | Study variance |
| subclass | SNCG | 4473 | 0.723 | 0.366 | 0.831 | 0.77 | Study variance |
| subclass | Endothelial | 6069 | 0.735 | 0.371 | 0.984 | 0.726 | Study variance |
| subclass | SMC | 861 | 0.765 | 0.352 | 0.983 | 0.772 | Study variance |
| subclass | T Cell | 567 | 0.786 | 0.289 | 1.0 | 0.781 | Study variance |
| subclass | L5/6 NP | 7182 | 0.803 | 0.382 | 0.957 | 0.798 | Study variance |
| subclass | LAMP5 | 13566 | 0.846 | 0.301 | 0.988 | 0.826 | Study variance |
| subclass | L6b | 8484 | 0.855 | 0.298 | 0.959 | 0.862 | Study variance |
| subclass | L6 CT | 8715 | 0.864 | 0.309 | 0.962 | 0.87 | Study variance |
| subclass | SST | 13839 | 0.888 | 0.256 | 0.939 | 0.909 | Study variance |
| subclass | PAX6 | 2310 | 0.892 | 0.241 | 0.933 | 0.926 | Study variance |
| subclass | VIP | 15309 | 0.896 | 0.218 | 0.956 | 0.904 | Study variance |

### Failure Modes (cell-type-level, cutoff=0)

| key | label | mode | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| subclass | L5 ET | Label escape | 0.404 | 0.957 | 0.388 |

### Macro F1 vs Per-Cell-Type Conflict

| key | method | per_query_macro | mean_of_label_means | delta |
| --- | --- | --- | --- | --- |
| global | scvi_knn | 0.95 | 0.95 | 0.0 |
| global | scvi_rf | 0.983 | 0.983 | 0.0 |
| global | seurat | 0.983 | 0.983 | 0.0 |
| family | scvi_knn | 0.949 | 0.91 | 0.039 |
| family | scvi_rf | 0.967 | 0.928 | 0.039 |
| family | seurat | 0.958 | 0.891 | 0.067 |
| class | scvi_knn | 0.881 | 0.863 | 0.018 |
| class | scvi_rf | 0.922 | 0.894 | 0.028 |
| class | seurat | 0.91 | 0.869 | 0.041 |
| subclass | scvi_knn | 0.879 | 0.825 | 0.054 |
| subclass | scvi_rf | 0.905 | 0.845 | 0.06 |
| subclass | seurat | 0.898 | 0.823 | 0.075 |
_Per-query macro F1 implicitly weights labels by their query abundance; mean of per-label means weights all labels equally. Disagreement on method ordering signals that one method dominates on abundant labels while another wins on rarer ones._

**Method-ordering disagreements:**
- **family**: per-query ranks ['scvi_rf', 'seurat', 'scvi_knn'] vs per-label-mean ranks ['scvi_rf', 'scvi_knn', 'seurat'].
- **subclass**: per-query ranks ['scvi_rf', 'seurat', 'scvi_knn'] vs per-label-mean ranks ['scvi_rf', 'scvi_knn', 'seurat'].

### F1 vs Compute Trade-off (per taxonomy level)

- **global**: 23 Pareto-optimal configs span F1 0.906–0.990 and 0.06–0.10 hours. Cheapest: **scVI kNN / Dissection DFC / ss=500** (F1=0.906, 0.06 h). Best F1: **Seurat / Dissection V1 / ss=100** (F1=0.990, 0.10 h) — +0.084 F1 costs +0.03 h.
- **family**: 25 Pareto-optimal configs span F1 0.783–0.984 and 0.06–0.55 hours. Cheapest: **scVI kNN / Dissection DFC / ss=500** (F1=0.783, 0.06 h). Best F1: **Seurat / Dissection AnG / ss=50** (F1=0.984, 0.55 h) — +0.201 F1 costs +0.48 h.
- **class**: 26 Pareto-optimal configs span F1 0.808–0.945 and 0.06–0.13 hours. Cheapest: **scVI kNN / Dissection DFC / ss=500** (F1=0.808, 0.06 h). Best F1: **Seurat / Dissection ACC / ss=500** (F1=0.945, 0.13 h) — +0.137 F1 costs +0.07 h.
- **subclass**: 24 Pareto-optimal configs span F1 0.806–0.929 and 0.06–0.10 hours. Cheapest: **scVI kNN / Dissection DFC / ss=500** (F1=0.806, 0.06 h). Best F1: **Seurat / SEA-AD DLPFC / ss=100** (F1=0.929, 0.10 h) — +0.124 F1 costs +0.03 h.

### Computational Time

| method | step | subsample_ref | mean_duration | mean_memory |
| --- | --- | --- | --- | --- |
| scVI RF/kNN | Query Processing | 100 | 0.019 | 1.84 |
| Seurat | Ref Processing | 50 | 0.496 | 1.564 |
| Seurat | Ref Processing | 100 | 0.038 | 2.509 |
| Seurat | Ref Processing | 500 | 0.075 | 8.609 |
| scVI RF/kNN | Prediction | 50 | 0.023 | 0.747 |
| scVI RF/kNN | Prediction | 100 | 0.025 | 0.743 |
| scVI RF/kNN | Prediction | 500 | 0.02 | 0.746 |
| scVI RF/kNN | Embedding | 50 | 0.026 | 0.701 |
| scVI RF/kNN | Embedding | 100 | 0.026 | 0.708 |
| scVI RF/kNN | Embedding | 500 | 0.025 | 0.738 |
| Seurat | Prediction | 50 | 0.026 | 0.664 |
| Seurat | Prediction | 100 | 0.035 | 0.967 |
| Seurat | Prediction | 500 | 0.034 | 2.629 |
| Seurat | Query Processing | 100 | 0.024 | 0.672 |


---
