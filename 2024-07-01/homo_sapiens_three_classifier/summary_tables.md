# Cell-Type Annotation Benchmarking: Raw Tables

Companion to `summary.md`. Full per-cell-type matrices, Pareto configs, reference coverage, pairwise contrasts.

---

# homo_sapiens

## Per-Cell-Type Cutoff Sensitivity (full tables)

### Global

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| Non-neuron | scvi_rf | 0.985 | 0.981 | 0.938 | 0.795 |
| Non-neuron | seurat | 0.985 | 0.983 | 0.977 | 0.948 |
| Glutamatergic | scvi_rf | 0.984 | 0.982 | 0.908 | 0.578 |
| Glutamatergic | seurat | 0.984 | 0.982 | 0.976 | 0.941 |
| GABAergic | scvi_rf | 0.98 | 0.978 | 0.904 | 0.728 |
| GABAergic | seurat | 0.98 | 0.979 | 0.977 | 0.945 |
| GABAergic | scvi_knn | 0.967 | 0.969 | 0.969 | 0.924 |
| Glutamatergic | scvi_knn | 0.944 | 0.953 | 0.922 | 0.796 |
| Non-neuron | scvi_knn | 0.94 | 0.949 | 0.948 | 0.931 |

### Family

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| OPC | scvi_rf | 0.985 | 0.98 | 0.935 | 0.83 |
| Oligodendrocyte | scvi_knn | 0.985 | 0.985 | 0.985 | 0.974 |
| Glutamatergic | scvi_rf | 0.984 | 0.982 | 0.908 | 0.578 |
| Glutamatergic | seurat | 0.984 | 0.982 | 0.976 | 0.941 |
| GABAergic | scvi_rf | 0.98 | 0.978 | 0.904 | 0.728 |
| GABAergic | seurat | 0.98 | 0.979 | 0.977 | 0.945 |
| Oligodendrocyte | scvi_rf | 0.978 | 0.976 | 0.944 | 0.789 |
| Astrocyte | scvi_rf | 0.977 | 0.972 | 0.917 | 0.768 |
| Astrocyte | scvi_knn | 0.975 | 0.976 | 0.971 | 0.924 |
| Oligodendrocyte | seurat | 0.975 | 0.97 | 0.97 | 0.959 |
| Astrocyte | seurat | 0.974 | 0.97 | 0.954 | 0.936 |
| GABAergic | scvi_knn | 0.967 | 0.969 | 0.969 | 0.924 |
| OPC | scvi_knn | 0.949 | 0.944 | 0.903 | 0.901 |
| OPC | seurat | 0.945 | 0.94 | 0.926 | 0.874 |
| Glutamatergic | scvi_knn | 0.944 | 0.953 | 0.922 | 0.796 |
| Microglia | scvi_rf | 0.922 | 0.917 | 0.848 | 0.614 |
| Microglia | scvi_knn | 0.912 | 0.909 | 0.906 | 0.755 |
| Vascular | seurat | 0.903 | 0.895 | 0.836 | 0.7 |
| Vascular | scvi_rf | 0.9 | 0.866 | 0.656 | 0.408 |
| Microglia | seurat | 0.899 | 0.887 | 0.877 | 0.795 |
| Vascular | scvi_knn | 0.838 | 0.826 | 0.8 | 0.673 |
| Immune | scvi_knn | 0.714 | 0.708 | 0.704 | 0.646 |
| Immune | scvi_rf | 0.698 | 0.665 | 0.633 | 0.409 |
| Immune | seurat | 0.467 | 0.387 | 0.364 | 0.334 |

**Family low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Immune | scvi_knn | 0.0 | 0.714 | 0.741 | 0.848 |
| Immune | scvi_knn | 0.05 | 0.714 | 0.741 | 0.848 |
| Immune | scvi_knn | 0.1 | 0.714 | 0.741 | 0.848 |
| Immune | scvi_knn | 0.15 | 0.714 | 0.741 | 0.848 |
| Immune | scvi_knn | 0.2 | 0.746 | 0.772 | 0.867 |
| Immune | scvi_knn | 0.25 | 0.708 | 0.732 | 0.849 |
| Immune | scvi_knn | 0.5 | 0.704 | 0.74 | 0.839 |
| Immune | scvi_knn | 0.75 | 0.646 | 0.868 | 0.675 |
| Immune | scvi_rf | 0.0 | 0.698 | 0.764 | 0.79 |
| Immune | scvi_rf | 0.05 | 0.698 | 0.764 | 0.79 |
| Immune | scvi_rf | 0.1 | 0.698 | 0.764 | 0.79 |
| Immune | scvi_rf | 0.15 | 0.695 | 0.762 | 0.786 |
| Immune | scvi_rf | 0.2 | 0.707 | 0.786 | 0.795 |
| Immune | scvi_rf | 0.25 | 0.665 | 0.74 | 0.765 |
| Immune | scvi_rf | 0.5 | 0.633 | 0.811 | 0.683 |
| Immune | scvi_rf | 0.75 | 0.409 | 0.95 | 0.402 |
| Immune | seurat | 0.0 | 0.467 | 0.612 | 0.554 |
| Immune | seurat | 0.05 | 0.467 | 0.612 | 0.554 |
| Immune | seurat | 0.1 | 0.467 | 0.612 | 0.554 |
| Immune | seurat | 0.15 | 0.467 | 0.612 | 0.554 |
| Immune | seurat | 0.2 | 0.506 | 0.625 | 0.593 |
| Immune | seurat | 0.25 | 0.387 | 0.497 | 0.481 |
| Immune | seurat | 0.5 | 0.364 | 0.519 | 0.448 |
| Immune | seurat | 0.75 | 0.334 | 0.701 | 0.358 |

### Class

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| OPC | scvi_rf | 0.984 | 0.98 | 0.935 | 0.83 |
| Oligodendrocyte | scvi_rf | 0.977 | 0.976 | 0.944 | 0.789 |
| Astrocyte | scvi_rf | 0.976 | 0.972 | 0.917 | 0.768 |
| Oligodendrocyte | seurat | 0.975 | 0.97 | 0.97 | 0.958 |
| Astrocyte | seurat | 0.974 | 0.969 | 0.953 | 0.936 |
| Chandelier | scvi_rf | 0.968 | 0.967 | 0.918 | 0.754 |
| Astrocyte | scvi_knn | 0.966 | 0.969 | 0.968 | 0.924 |
| Chandelier | scvi_knn | 0.962 | 0.963 | 0.963 | 0.952 |
| L2/3-6 IT | scvi_rf | 0.959 | 0.961 | 0.901 | 0.575 |
| Chandelier | seurat | 0.954 | 0.987 | 0.987 | 0.955 |
| OPC | scvi_knn | 0.949 | 0.944 | 0.903 | 0.901 |
| OPC | seurat | 0.945 | 0.94 | 0.926 | 0.874 |
| L2/3-6 IT | seurat | 0.933 | 0.945 | 0.941 | 0.912 |
| PVALB | seurat | 0.925 | 0.926 | 0.926 | 0.9 |
| PVALB | scvi_knn | 0.924 | 0.926 | 0.926 | 0.894 |
| Microglia | scvi_rf | 0.922 | 0.917 | 0.848 | 0.614 |
| Oligodendrocyte | scvi_knn | 0.914 | 0.929 | 0.934 | 0.949 |
| PVALB | scvi_rf | 0.913 | 0.912 | 0.866 | 0.706 |
| Microglia | scvi_knn | 0.912 | 0.909 | 0.906 | 0.755 |
| VIP | scvi_rf | 0.911 | 0.919 | 0.852 | 0.651 |
| PAX6 | seurat | 0.901 | 0.933 | 0.929 | 0.899 |
| Vascular | scvi_rf | 0.899 | 0.866 | 0.656 | 0.408 |
| Microglia | seurat | 0.898 | 0.886 | 0.876 | 0.795 |
| Vascular | seurat | 0.898 | 0.888 | 0.834 | 0.7 |
| VIP | scvi_knn | 0.895 | 0.907 | 0.905 | 0.869 |
| SST | scvi_rf | 0.892 | 0.899 | 0.855 | 0.691 |
| PAX6 | scvi_rf | 0.889 | 0.892 | 0.752 | 0.57 |
| SST | scvi_knn | 0.889 | 0.895 | 0.9 | 0.88 |
| PAX6 | scvi_knn | 0.886 | 0.887 | 0.875 | 0.791 |
| SST | seurat | 0.885 | 0.889 | 0.89 | 0.874 |
| VIP | seurat | 0.882 | 0.913 | 0.908 | 0.859 |
| LAMP5 | scvi_rf | 0.856 | 0.855 | 0.802 | 0.639 |
| LAMP5 | seurat | 0.85 | 0.858 | 0.856 | 0.825 |
| L2/3-6 IT | scvi_knn | 0.848 | 0.888 | 0.868 | 0.777 |
| deep layer non-IT | scvi_rf | 0.841 | 0.855 | 0.8 | 0.603 |
| LAMP5 | scvi_knn | 0.835 | 0.839 | 0.834 | 0.798 |
| deep layer non-IT | seurat | 0.834 | 0.857 | 0.856 | 0.84 |
| Vascular | scvi_knn | 0.83 | 0.82 | 0.798 | 0.673 |
| SNCG | scvi_knn | 0.732 | 0.738 | 0.727 | 0.669 |
| SNCG | scvi_rf | 0.72 | 0.721 | 0.614 | 0.43 |
| SNCG | seurat | 0.717 | 0.753 | 0.743 | 0.681 |
| Immune | scvi_knn | 0.703 | 0.702 | 0.702 | 0.645 |
| deep layer non-IT | scvi_knn | 0.695 | 0.758 | 0.772 | 0.748 |
| Immune | scvi_rf | 0.694 | 0.665 | 0.633 | 0.409 |
| Immune | seurat | 0.466 | 0.386 | 0.364 | 0.334 |

**Class low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| Immune | scvi_knn | 0.0 | 0.703 | 0.724 | 0.848 |
| Immune | scvi_knn | 0.05 | 0.703 | 0.724 | 0.848 |
| Immune | scvi_knn | 0.1 | 0.703 | 0.724 | 0.848 |
| Immune | scvi_knn | 0.15 | 0.703 | 0.724 | 0.848 |
| Immune | scvi_knn | 0.2 | 0.734 | 0.756 | 0.867 |
| Immune | scvi_knn | 0.25 | 0.702 | 0.725 | 0.849 |
| Immune | scvi_knn | 0.5 | 0.702 | 0.737 | 0.839 |
| Immune | scvi_knn | 0.75 | 0.645 | 0.867 | 0.675 |
| Immune | scvi_rf | 0.0 | 0.694 | 0.755 | 0.79 |
| Immune | scvi_rf | 0.05 | 0.694 | 0.755 | 0.79 |
| Immune | scvi_rf | 0.1 | 0.694 | 0.755 | 0.79 |
| Immune | scvi_rf | 0.15 | 0.691 | 0.754 | 0.786 |
| Immune | scvi_rf | 0.2 | 0.702 | 0.778 | 0.795 |
| Immune | scvi_rf | 0.25 | 0.665 | 0.74 | 0.765 |
| Immune | scvi_rf | 0.5 | 0.633 | 0.811 | 0.683 |
| Immune | scvi_rf | 0.75 | 0.409 | 0.95 | 0.402 |
| Immune | seurat | 0.0 | 0.466 | 0.593 | 0.554 |
| Immune | seurat | 0.05 | 0.466 | 0.593 | 0.554 |
| Immune | seurat | 0.1 | 0.466 | 0.593 | 0.554 |
| Immune | seurat | 0.15 | 0.466 | 0.593 | 0.554 |
| Immune | seurat | 0.2 | 0.505 | 0.607 | 0.593 |
| Immune | seurat | 0.25 | 0.386 | 0.469 | 0.481 |
| Immune | seurat | 0.5 | 0.364 | 0.516 | 0.448 |
| Immune | seurat | 0.75 | 0.334 | 0.701 | 0.358 |

### Subclass

| label | method | F1(0.0) | F1(0.25) | F1(0.5) | F1(0.75) |
| --- | --- | --- | --- | --- | --- |
| OPC | scvi_rf | 0.984 | 0.98 | 0.935 | 0.83 |
| Oligodendrocyte | scvi_rf | 0.977 | 0.976 | 0.944 | 0.789 |
| Astrocyte | scvi_rf | 0.976 | 0.972 | 0.917 | 0.768 |
| Oligodendrocyte | seurat | 0.975 | 0.97 | 0.97 | 0.958 |
| Astrocyte | seurat | 0.974 | 0.969 | 0.953 | 0.936 |
| Chandelier | scvi_rf | 0.967 | 0.966 | 0.918 | 0.754 |
| Astrocyte | scvi_knn | 0.966 | 0.969 | 0.968 | 0.924 |
| Chandelier | scvi_knn | 0.962 | 0.962 | 0.962 | 0.951 |
| L2/3-6 IT | scvi_rf | 0.958 | 0.961 | 0.901 | 0.575 |
| Chandelier | seurat | 0.954 | 0.987 | 0.987 | 0.955 |
| OPC | scvi_knn | 0.949 | 0.944 | 0.903 | 0.901 |
| OPC | seurat | 0.945 | 0.94 | 0.926 | 0.874 |
| L2/3-6 IT | seurat | 0.933 | 0.945 | 0.941 | 0.912 |
| PVALB | seurat | 0.925 | 0.926 | 0.926 | 0.9 |
| PVALB | scvi_knn | 0.924 | 0.926 | 0.926 | 0.894 |
| Microglia | scvi_rf | 0.922 | 0.917 | 0.848 | 0.614 |
| Oligodendrocyte | scvi_knn | 0.914 | 0.929 | 0.934 | 0.949 |
| PVALB | scvi_rf | 0.913 | 0.912 | 0.866 | 0.706 |
| Microglia | scvi_knn | 0.912 | 0.909 | 0.906 | 0.755 |
| VIP | scvi_rf | 0.911 | 0.919 | 0.852 | 0.651 |
| PAX6 | seurat | 0.901 | 0.933 | 0.929 | 0.899 |
| L6b | seurat | 0.9 | 0.903 | 0.902 | 0.874 |
| Microglia | seurat | 0.898 | 0.886 | 0.876 | 0.795 |
| VIP | scvi_knn | 0.895 | 0.907 | 0.905 | 0.869 |
| SST | scvi_rf | 0.892 | 0.899 | 0.855 | 0.691 |
| PAX6 | scvi_rf | 0.889 | 0.892 | 0.752 | 0.57 |
| SST | scvi_knn | 0.889 | 0.895 | 0.9 | 0.88 |
| T Cell | scvi_rf | 0.888 | 0.891 | 0.872 | 0.638 |
| PAX6 | scvi_knn | 0.886 | 0.887 | 0.875 | 0.791 |
| SST | seurat | 0.885 | 0.889 | 0.89 | 0.874 |
| VIP | seurat | 0.882 | 0.913 | 0.908 | 0.859 |
| T Cell | scvi_knn | 0.881 | 0.881 | 0.881 | 0.881 |
| L6 CT | seurat | 0.881 | 0.886 | 0.884 | 0.839 |
| L6 CT | scvi_knn | 0.876 | 0.877 | 0.877 | 0.762 |
| LAMP5 | scvi_rf | 0.855 | 0.855 | 0.802 | 0.639 |
| SMC | scvi_rf | 0.855 | 0.846 | 0.618 | 0.309 |
| LAMP5 | seurat | 0.85 | 0.857 | 0.856 | 0.825 |
| L6b | scvi_rf | 0.847 | 0.842 | 0.77 | 0.535 |
| L2/3-6 IT | scvi_knn | 0.847 | 0.887 | 0.867 | 0.777 |
| L6 CT | scvi_rf | 0.836 | 0.838 | 0.756 | 0.495 |
| LAMP5 | scvi_knn | 0.833 | 0.837 | 0.833 | 0.798 |
| L6b | scvi_knn | 0.817 | 0.833 | 0.832 | 0.693 |
| L5/6 NP | scvi_knn | 0.811 | 0.811 | 0.811 | 0.807 |
| L5/6 NP | scvi_rf | 0.802 | 0.802 | 0.785 | 0.757 |
| L5/6 NP | seurat | 0.795 | 0.816 | 0.816 | 0.81 |
| Endothelial | scvi_rf | 0.774 | 0.758 | 0.648 | 0.454 |
| VLMC | seurat | 0.76 | 0.762 | 0.756 | 0.666 |
| Pericyte | scvi_knn | 0.752 | 0.747 | 0.696 | 0.368 |
| SMC | scvi_knn | 0.738 | 0.762 | 0.687 | 0.514 |
| SNCG | scvi_knn | 0.732 | 0.738 | 0.727 | 0.669 |
| Pericyte | scvi_rf | 0.726 | 0.72 | 0.345 | 0.086 |
| Endothelial | seurat | 0.722 | 0.727 | 0.694 | 0.598 |
| SNCG | scvi_rf | 0.72 | 0.721 | 0.614 | 0.43 |
| SNCG | seurat | 0.717 | 0.753 | 0.743 | 0.681 |
| Endothelial | scvi_knn | 0.711 | 0.703 | 0.694 | 0.635 |
| SMC | seurat | 0.703 | 0.627 | 0.578 | 0.465 |
| Pericyte | seurat | 0.672 | 0.693 | 0.641 | 0.562 |
| VLMC | scvi_rf | 0.662 | 0.626 | 0.274 | 0.114 |
| VLMC | scvi_knn | 0.619 | 0.598 | 0.575 | 0.455 |
| T Cell | seurat | 0.588 | 0.45 | 0.441 | 0.422 |
| L5 ET | scvi_knn | 0.418 | 0.408 | 0.383 | 0.349 |
| L5 ET | seurat | 0.412 | 0.417 | 0.409 | 0.385 |
| L5 ET | scvi_rf | 0.381 | 0.376 | 0.338 | 0.272 |

**Subclass low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

| label | method | cutoff | F1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| L5 ET | scvi_knn | 0.0 | 0.418 | 0.964 | 0.399 |
| L5 ET | scvi_knn | 0.05 | 0.418 | 0.964 | 0.399 |
| L5 ET | scvi_knn | 0.1 | 0.418 | 0.964 | 0.399 |
| L5 ET | scvi_knn | 0.15 | 0.418 | 0.964 | 0.399 |
| L5 ET | scvi_knn | 0.2 | 0.392 | 0.975 | 0.371 |
| L5 ET | scvi_knn | 0.25 | 0.408 | 0.964 | 0.39 |
| L5 ET | scvi_knn | 0.5 | 0.383 | 0.967 | 0.37 |
| L5 ET | scvi_knn | 0.75 | 0.349 | 0.969 | 0.34 |
| L5 ET | scvi_rf | 0.0 | 0.381 | 0.945 | 0.37 |
| L5 ET | scvi_rf | 0.05 | 0.381 | 0.945 | 0.37 |
| L5 ET | scvi_rf | 0.1 | 0.381 | 0.945 | 0.37 |
| L5 ET | scvi_rf | 0.15 | 0.381 | 0.946 | 0.37 |
| L5 ET | scvi_rf | 0.2 | 0.36 | 0.961 | 0.346 |
| L5 ET | scvi_rf | 0.25 | 0.376 | 0.954 | 0.365 |
| L5 ET | scvi_rf | 0.5 | 0.338 | 0.978 | 0.33 |
| L5 ET | scvi_rf | 0.75 | 0.272 | 0.992 | 0.263 |
| L5 ET | seurat | 0.0 | 0.412 | 0.962 | 0.396 |
| L5 ET | seurat | 0.05 | 0.412 | 0.962 | 0.396 |
| L5 ET | seurat | 0.1 | 0.412 | 0.962 | 0.396 |
| L5 ET | seurat | 0.15 | 0.412 | 0.962 | 0.396 |
| L5 ET | seurat | 0.2 | 0.406 | 0.973 | 0.39 |
| L5 ET | seurat | 0.25 | 0.417 | 0.961 | 0.402 |
| L5 ET | seurat | 0.5 | 0.409 | 0.959 | 0.395 |
| L5 ET | seurat | 0.75 | 0.385 | 0.958 | 0.373 |

## Study Variance — Full Hard-Label Tables

_See summary.md → Study Variance for the per-label worst-case summary._

**family — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| family | Vascular | 15 | 0.032 | 0.048 |
| family | Immune | 9 | 0.047 | 0.077 |
| family | Immune | 9 | 0.05 | 0.091 |
| family | Vascular | 15 | 0.07 | 0.09 |
| family | Vascular | 15 | 0.191 | 0.127 |
| family | Vascular | 15 | 0.228 | 0.199 |
| family | Vascular | 15 | 0.248 | 0.196 |
| family | OPC | 15 | 0.354 | 0.191 |
| family | OPC | 15 | 0.381 | 0.166 |
| family | Vascular | 15 | 0.431 | 0.217 |
| family | Microglia | 16 | 0.447 | 0.111 |
| family | OPC | 15 | 0.47 | 0.261 |
| family | OPC | 15 | 0.51 | 0.21 |
| family | Immune | 9 | 0.535 | 0.411 |
| family | Vascular | 15 | 0.54 | 0.276 |
| family | OPC | 15 | 0.569 | 0.205 |
| family | OPC | 15 | 0.59 | 0.177 |
| family | Astrocyte | 16 | 0.612 | 0.217 |
| family | Microglia | 16 | 0.612 | 0.228 |
| family | Microglia | 16 | 0.619 | 0.23 |
| family | Vascular | 15 | 0.626 | 0.242 |
| family | Microglia | 16 | 0.631 | 0.175 |
| family | Microglia | 16 | 0.635 | 0.252 |
| family | Oligodendrocyte | 16 | 0.649 | 0.201 |
| family | Immune | 9 | 0.656 | 0.203 |
| family | Immune | 9 | 0.658 | 0.252 |
| family | Immune | 9 | 0.664 | 0.181 |
| family | Microglia | 16 | 0.666 | 0.165 |
| family | Immune | 9 | 0.67 | 0.216 |
| family | Immune | 9 | 0.672 | 0.234 |
| family | Immune | 9 | 0.673 | 0.224 |
| family | Microglia | 16 | 0.684 | 0.167 |
| family | Immune | 9 | 0.685 | 0.216 |
| family | Vascular | 15 | 0.692 | 0.238 |
| family | Immune | 9 | 0.694 | 0.207 |
| family | Microglia | 16 | 0.703 | 0.247 |
| family | Microglia | 16 | 0.703 | 0.214 |
| family | Microglia | 16 | 0.704 | 0.182 |
| family | Immune | 9 | 0.705 | 0.244 |
| family | Vascular | 15 | 0.706 | 0.235 |
| family | Microglia | 16 | 0.709 | 0.189 |
| family | Immune | 9 | 0.712 | 0.272 |
| family | Immune | 9 | 0.716 | 0.263 |
| family | Microglia | 16 | 0.716 | 0.183 |
| family | Immune | 9 | 0.72 | 0.231 |
| family | Immune | 9 | 0.725 | 0.233 |
| family | Vascular | 15 | 0.737 | 0.234 |
| family | Immune | 9 | 0.76 | 0.235 |
| family | Immune | 9 | 0.765 | 0.202 |
| family | Vascular | 15 | 0.774 | 0.239 |
| family | Vascular | 15 | 0.778 | 0.235 |
| family | OPC | 15 | 0.805 | 0.258 |
| family | Vascular | 15 | 0.811 | 0.247 |
| family | Vascular | 15 | 0.815 | 0.255 |
| family | Vascular | 15 | 0.818 | 0.246 |
| family | Microglia | 16 | 0.83 | 0.22 |
| family | Vascular | 15 | 0.846 | 0.246 |
| family | Vascular | 15 | 0.851 | 0.249 |
| family | OPC | 15 | 0.859 | 0.245 |
| family | Vascular | 15 | 0.861 | 0.24 |
| family | Vascular | 15 | 0.863 | 0.257 |
| family | Vascular | 15 | 0.864 | 0.244 |
| family | Vascular | 15 | 0.867 | 0.246 |
| family | Vascular | 15 | 0.867 | 0.24 |
| family | Vascular | 15 | 0.869 | 0.227 |
| family | Vascular | 15 | 0.878 | 0.248 |
| family | Vascular | 15 | 0.88 | 0.25 |
| family | Vascular | 15 | 0.888 | 0.242 |
| family | Vascular | 15 | 0.89 | 0.243 |
| family | Vascular | 15 | 0.892 | 0.241 |
| family | Vascular | 15 | 0.893 | 0.243 |
| family | Vascular | 15 | 0.893 | 0.244 |
| family | Vascular | 15 | 0.895 | 0.24 |
| family | Vascular | 15 | 0.895 | 0.24 |
| family | Vascular | 15 | 0.897 | 0.24 |
| family | Vascular | 15 | 0.898 | 0.247 |
| family | Vascular | 15 | 0.898 | 0.248 |
| family | Vascular | 15 | 0.899 | 0.241 |
| family | Vascular | 15 | 0.899 | 0.234 |
| family | Vascular | 15 | 0.9 | 0.245 |
| family | Vascular | 15 | 0.9 | 0.235 |
| family | Vascular | 15 | 0.901 | 0.241 |
| family | Vascular | 15 | 0.901 | 0.238 |
| family | Vascular | 15 | 0.901 | 0.232 |
| family | Vascular | 15 | 0.901 | 0.246 |
| family | Vascular | 15 | 0.902 | 0.248 |
| family | Vascular | 15 | 0.902 | 0.241 |
| family | Vascular | 15 | 0.904 | 0.237 |
| family | Vascular | 15 | 0.905 | 0.243 |
| family | Vascular | 15 | 0.905 | 0.239 |
| family | Vascular | 15 | 0.905 | 0.247 |
| family | Vascular | 15 | 0.906 | 0.242 |
| family | Vascular | 15 | 0.906 | 0.242 |
| family | Vascular | 15 | 0.906 | 0.242 |
| family | Vascular | 15 | 0.906 | 0.233 |
| family | Vascular | 15 | 0.907 | 0.245 |
| family | Vascular | 15 | 0.907 | 0.242 |
| family | Vascular | 15 | 0.907 | 0.245 |
| family | Vascular | 15 | 0.907 | 0.243 |
| family | Vascular | 15 | 0.907 | 0.242 |
| family | Vascular | 15 | 0.907 | 0.226 |
| family | Vascular | 15 | 0.907 | 0.243 |
| family | Vascular | 15 | 0.908 | 0.242 |
| family | Vascular | 15 | 0.908 | 0.244 |
| family | Vascular | 15 | 0.908 | 0.243 |
| family | Vascular | 15 | 0.908 | 0.244 |
| family | Vascular | 15 | 0.908 | 0.236 |
| family | Vascular | 15 | 0.909 | 0.243 |
| family | Vascular | 15 | 0.909 | 0.243 |
| family | Vascular | 15 | 0.909 | 0.247 |
| family | Vascular | 15 | 0.91 | 0.241 |
| family | Vascular | 15 | 0.91 | 0.243 |
| family | Vascular | 15 | 0.91 | 0.245 |
| family | Vascular | 15 | 0.91 | 0.243 |
| family | Vascular | 15 | 0.91 | 0.238 |
| family | Vascular | 15 | 0.91 | 0.243 |
| family | Vascular | 15 | 0.91 | 0.237 |
| family | Vascular | 15 | 0.911 | 0.248 |
| family | Vascular | 15 | 0.912 | 0.246 |
| family | Vascular | 15 | 0.913 | 0.249 |
| family | Vascular | 15 | 0.913 | 0.221 |
| family | Vascular | 15 | 0.914 | 0.225 |
| family | Vascular | 15 | 0.914 | 0.249 |
| family | Vascular | 15 | 0.914 | 0.248 |
| family | Vascular | 15 | 0.914 | 0.227 |
| family | Vascular | 15 | 0.915 | 0.25 |
| family | Vascular | 15 | 0.915 | 0.249 |
| family | Vascular | 15 | 0.915 | 0.25 |
| family | Vascular | 15 | 0.915 | 0.25 |
| family | Vascular | 15 | 0.916 | 0.25 |
| family | Vascular | 15 | 0.916 | 0.247 |
| family | Vascular | 15 | 0.916 | 0.221 |
| family | Vascular | 15 | 0.917 | 0.24 |
| family | Vascular | 15 | 0.917 | 0.247 |
| family | Vascular | 15 | 0.918 | 0.245 |
| family | Vascular | 15 | 0.918 | 0.249 |
| family | Vascular | 15 | 0.919 | 0.247 |
| family | Vascular | 15 | 0.921 | 0.242 |
| family | Vascular | 15 | 0.923 | 0.224 |
| family | Vascular | 15 | 0.924 | 0.22 |

**class — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| class | PAX6 | 8 | 0.0 | 0.0 |
| class | SNCG | 9 | 0.0 | 0.0 |
| class | Chandelier | 10 | 0.028 | 0.055 |
| class | Vascular | 15 | 0.032 | 0.048 |
| class | Immune | 9 | 0.042 | 0.067 |
| class | Immune | 9 | 0.05 | 0.091 |
| class | Vascular | 15 | 0.07 | 0.09 |
| class | Vascular | 15 | 0.191 | 0.127 |
| class | Vascular | 15 | 0.228 | 0.199 |
| class | Vascular | 15 | 0.248 | 0.196 |
| class | OPC | 15 | 0.354 | 0.191 |
| class | deep layer non-IT | 13 | 0.359 | 0.101 |
| class | deep layer non-IT | 13 | 0.367 | 0.089 |
| class | L2/3-6 IT | 13 | 0.368 | 0.124 |
| class | deep layer non-IT | 13 | 0.38 | 0.162 |
| class | OPC | 15 | 0.381 | 0.166 |
| class | deep layer non-IT | 13 | 0.383 | 0.112 |
| class | deep layer non-IT | 13 | 0.41 | 0.1 |
| class | VIP | 12 | 0.422 | 0.104 |
| class | Vascular | 15 | 0.431 | 0.217 |
| class | Microglia | 16 | 0.441 | 0.117 |
| class | deep layer non-IT | 13 | 0.443 | 0.09 |
| class | OPC | 15 | 0.47 | 0.261 |
| class | deep layer non-IT | 13 | 0.484 | 0.117 |
| class | L2/3-6 IT | 13 | 0.488 | 0.118 |
| class | deep layer non-IT | 13 | 0.506 | 0.097 |
| class | OPC | 15 | 0.51 | 0.21 |
| class | Immune | 9 | 0.535 | 0.411 |
| class | deep layer non-IT | 13 | 0.537 | 0.101 |
| class | Vascular | 15 | 0.54 | 0.276 |
| class | deep layer non-IT | 13 | 0.55 | 0.089 |
| class | deep layer non-IT | 13 | 0.553 | 0.105 |
| class | deep layer non-IT | 13 | 0.558 | 0.108 |
| class | OPC | 15 | 0.569 | 0.205 |
| class | deep layer non-IT | 13 | 0.578 | 0.086 |
| class | OPC | 15 | 0.59 | 0.177 |
| class | deep layer non-IT | 13 | 0.593 | 0.132 |
| class | deep layer non-IT | 13 | 0.601 | 0.117 |
| class | deep layer non-IT | 13 | 0.604 | 0.115 |
| class | deep layer non-IT | 13 | 0.604 | 0.112 |
| class | deep layer non-IT | 13 | 0.61 | 0.081 |
| class | deep layer non-IT | 13 | 0.611 | 0.122 |
| class | Astrocyte | 16 | 0.612 | 0.217 |
| class | Microglia | 16 | 0.612 | 0.228 |
| class | Microglia | 16 | 0.618 | 0.229 |
| class | Immune | 9 | 0.621 | 0.218 |
| class | Vascular | 15 | 0.626 | 0.242 |
| class | L2/3-6 IT | 13 | 0.63 | 0.084 |
| class | L2/3-6 IT | 13 | 0.631 | 0.054 |
| class | Microglia | 16 | 0.631 | 0.175 |
| class | deep layer non-IT | 13 | 0.632 | 0.089 |
| class | Microglia | 16 | 0.635 | 0.252 |
| class | Immune | 9 | 0.635 | 0.19 |
| class | deep layer non-IT | 13 | 0.637 | 0.091 |
| class | Oligodendrocyte | 16 | 0.649 | 0.201 |
| class | SNCG | 9 | 0.651 | 0.223 |
| class | Immune | 9 | 0.653 | 0.207 |
| class | Immune | 9 | 0.664 | 0.181 |
| class | Microglia | 16 | 0.665 | 0.165 |
| class | deep layer non-IT | 13 | 0.665 | 0.132 |
| class | L2/3-6 IT | 13 | 0.667 | 0.101 |
| class | Immune | 9 | 0.668 | 0.228 |
| class | Immune | 9 | 0.668 | 0.217 |
| class | Immune | 9 | 0.672 | 0.234 |
| class | deep layer non-IT | 13 | 0.675 | 0.149 |
| class | Immune | 9 | 0.676 | 0.225 |
| class | deep layer non-IT | 13 | 0.679 | 0.178 |
| class | Microglia | 16 | 0.684 | 0.167 |
| class | deep layer non-IT | 13 | 0.688 | 0.108 |
| class | Vascular | 15 | 0.692 | 0.238 |
| class | deep layer non-IT | 13 | 0.694 | 0.143 |
| class | PAX6 | 8 | 0.698 | 0.134 |
| class | L2/3-6 IT | 13 | 0.702 | 0.049 |
| class | Microglia | 16 | 0.703 | 0.247 |
| class | Microglia | 16 | 0.703 | 0.214 |
| class | Microglia | 16 | 0.704 | 0.182 |
| class | SST | 13 | 0.705 | 0.121 |
| class | Immune | 9 | 0.705 | 0.244 |
| class | Vascular | 15 | 0.706 | 0.235 |
| class | Microglia | 16 | 0.709 | 0.189 |
| class | Immune | 9 | 0.712 | 0.272 |
| class | Immune | 9 | 0.715 | 0.237 |
| class | Microglia | 16 | 0.716 | 0.183 |
| class | Immune | 9 | 0.716 | 0.263 |
| class | SNCG | 9 | 0.722 | 0.196 |
| class | Immune | 9 | 0.722 | 0.237 |
| class | Immune | 9 | 0.723 | 0.189 |
| class | deep layer non-IT | 13 | 0.726 | 0.181 |
| class | PVALB | 13 | 0.73 | 0.248 |
| class | SNCG | 9 | 0.73 | 0.179 |
| class | L2/3-6 IT | 13 | 0.731 | 0.06 |
| class | Vascular | 15 | 0.737 | 0.234 |
| class | deep layer non-IT | 13 | 0.737 | 0.171 |
| class | SNCG | 9 | 0.738 | 0.21 |
| class | SNCG | 9 | 0.739 | 0.195 |
| class | deep layer non-IT | 13 | 0.739 | 0.21 |
| class | PVALB | 13 | 0.741 | 0.247 |
| class | SNCG | 9 | 0.741 | 0.199 |
| class | SNCG | 9 | 0.744 | 0.208 |
| class | L2/3-6 IT | 13 | 0.745 | 0.04 |
| class | deep layer non-IT | 13 | 0.746 | 0.222 |
| class | L2/3-6 IT | 13 | 0.746 | 0.082 |
| class | deep layer non-IT | 13 | 0.749 | 0.154 |
| class | deep layer non-IT | 13 | 0.749 | 0.256 |
| class | L2/3-6 IT | 13 | 0.75 | 0.063 |
| class | SNCG | 9 | 0.75 | 0.204 |
| class | PVALB | 13 | 0.755 | 0.244 |
| class | Immune | 9 | 0.757 | 0.242 |
| class | deep layer non-IT | 13 | 0.759 | 0.27 |
| class | SNCG | 9 | 0.76 | 0.2 |
| class | deep layer non-IT | 13 | 0.768 | 0.216 |
| class | deep layer non-IT | 13 | 0.77 | 0.246 |
| class | deep layer non-IT | 13 | 0.77 | 0.256 |
| class | deep layer non-IT | 13 | 0.77 | 0.218 |
| class | Vascular | 15 | 0.772 | 0.249 |
| class | deep layer non-IT | 13 | 0.773 | 0.237 |
| class | Vascular | 15 | 0.774 | 0.239 |
| class | PVALB | 13 | 0.777 | 0.25 |
| class | Vascular | 15 | 0.778 | 0.235 |
| class | deep layer non-IT | 13 | 0.778 | 0.203 |
| class | PVALB | 13 | 0.779 | 0.262 |
| class | deep layer non-IT | 13 | 0.779 | 0.233 |
| class | PVALB | 13 | 0.78 | 0.265 |
| class | deep layer non-IT | 13 | 0.781 | 0.24 |
| class | PVALB | 13 | 0.783 | 0.256 |
| class | deep layer non-IT | 13 | 0.784 | 0.23 |
| class | deep layer non-IT | 13 | 0.786 | 0.238 |
| class | deep layer non-IT | 13 | 0.786 | 0.24 |
| class | deep layer non-IT | 13 | 0.788 | 0.239 |
| class | PVALB | 13 | 0.788 | 0.261 |
| class | PVALB | 13 | 0.789 | 0.246 |
| class | PVALB | 13 | 0.791 | 0.266 |
| class | PVALB | 13 | 0.792 | 0.258 |
| class | deep layer non-IT | 13 | 0.795 | 0.226 |
| class | PVALB | 13 | 0.796 | 0.253 |
| class | deep layer non-IT | 13 | 0.797 | 0.229 |
| class | deep layer non-IT | 13 | 0.799 | 0.222 |
| class | PVALB | 13 | 0.8 | 0.261 |
| class | deep layer non-IT | 13 | 0.8 | 0.222 |
| class | PVALB | 13 | 0.8 | 0.255 |
| class | PVALB | 13 | 0.801 | 0.26 |
| class | PVALB | 13 | 0.802 | 0.259 |
| class | PVALB | 13 | 0.802 | 0.263 |
| class | PVALB | 13 | 0.802 | 0.262 |
| class | PVALB | 13 | 0.803 | 0.252 |
| class | deep layer non-IT | 13 | 0.803 | 0.221 |
| class | PVALB | 13 | 0.803 | 0.26 |
| class | OPC | 15 | 0.805 | 0.258 |
| class | deep layer non-IT | 13 | 0.806 | 0.235 |
| class | deep layer non-IT | 13 | 0.806 | 0.23 |
| class | deep layer non-IT | 13 | 0.807 | 0.23 |
| class | PVALB | 13 | 0.807 | 0.257 |
| class | PVALB | 13 | 0.808 | 0.257 |
| class | PVALB | 13 | 0.808 | 0.263 |
| class | deep layer non-IT | 13 | 0.808 | 0.231 |
| class | deep layer non-IT | 13 | 0.808 | 0.21 |
| class | PVALB | 13 | 0.808 | 0.264 |
| class | PVALB | 13 | 0.809 | 0.263 |
| class | PVALB | 13 | 0.809 | 0.262 |
| class | PVALB | 13 | 0.81 | 0.263 |
| class | PVALB | 13 | 0.81 | 0.267 |
| class | PAX6 | 8 | 0.81 | 0.216 |
| class | Vascular | 15 | 0.811 | 0.247 |
| class | deep layer non-IT | 13 | 0.811 | 0.223 |
| class | PVALB | 13 | 0.812 | 0.258 |
| class | deep layer non-IT | 13 | 0.812 | 0.22 |
| class | deep layer non-IT | 13 | 0.814 | 0.203 |
| class | deep layer non-IT | 13 | 0.814 | 0.222 |
| class | Vascular | 15 | 0.814 | 0.255 |
| class | PVALB | 13 | 0.816 | 0.265 |
| class | PVALB | 13 | 0.816 | 0.263 |
| class | deep layer non-IT | 13 | 0.817 | 0.204 |
| class | Vascular | 15 | 0.818 | 0.246 |
| class | PVALB | 13 | 0.819 | 0.265 |
| class | PAX6 | 8 | 0.82 | 0.218 |
| class | PVALB | 13 | 0.82 | 0.262 |
| class | PVALB | 13 | 0.821 | 0.267 |
| class | PVALB | 13 | 0.822 | 0.263 |
| class | PVALB | 13 | 0.823 | 0.267 |
| class | PVALB | 13 | 0.823 | 0.256 |
| class | PVALB | 13 | 0.824 | 0.265 |
| class | PVALB | 13 | 0.824 | 0.261 |
| class | PVALB | 13 | 0.825 | 0.262 |
| class | deep layer non-IT | 13 | 0.827 | 0.21 |
| class | Microglia | 16 | 0.829 | 0.22 |
| class | deep layer non-IT | 13 | 0.829 | 0.208 |
| class | PVALB | 13 | 0.829 | 0.264 |
| class | PVALB | 13 | 0.829 | 0.262 |
| class | PVALB | 13 | 0.829 | 0.266 |
| class | PVALB | 13 | 0.83 | 0.265 |
| class | PVALB | 13 | 0.83 | 0.262 |
| class | PVALB | 13 | 0.831 | 0.263 |
| class | deep layer non-IT | 13 | 0.832 | 0.202 |
| class | PVALB | 13 | 0.833 | 0.262 |
| class | PVALB | 13 | 0.834 | 0.263 |
| class | PVALB | 13 | 0.835 | 0.264 |
| class | deep layer non-IT | 13 | 0.836 | 0.208 |
| class | PVALB | 13 | 0.836 | 0.264 |
| class | PVALB | 13 | 0.837 | 0.265 |
| class | Vascular | 15 | 0.838 | 0.237 |
| class | Vascular | 15 | 0.839 | 0.223 |
| class | PVALB | 13 | 0.839 | 0.266 |
| class | Vascular | 15 | 0.846 | 0.246 |
| class | PVALB | 13 | 0.849 | 0.202 |
| class | Vascular | 15 | 0.849 | 0.248 |
| class | Vascular | 15 | 0.849 | 0.229 |
| class | PVALB | 13 | 0.853 | 0.202 |
| class | Vascular | 15 | 0.854 | 0.254 |
| class | OPC | 15 | 0.859 | 0.245 |
| class | Vascular | 15 | 0.86 | 0.235 |
| class | Vascular | 15 | 0.861 | 0.24 |
| class | Vascular | 15 | 0.862 | 0.256 |
| class | Vascular | 15 | 0.864 | 0.244 |
| class | Vascular | 15 | 0.867 | 0.246 |
| class | Vascular | 15 | 0.867 | 0.24 |
| class | Vascular | 15 | 0.868 | 0.232 |
| class | Vascular | 15 | 0.869 | 0.235 |
| class | Vascular | 15 | 0.871 | 0.247 |
| class | Vascular | 15 | 0.877 | 0.248 |
| class | Vascular | 15 | 0.88 | 0.235 |
| class | Vascular | 15 | 0.887 | 0.243 |
| class | Vascular | 15 | 0.888 | 0.242 |
| class | Vascular | 15 | 0.888 | 0.239 |
| class | Vascular | 15 | 0.892 | 0.241 |
| class | Vascular | 15 | 0.893 | 0.243 |
| class | Vascular | 15 | 0.893 | 0.244 |
| class | Vascular | 15 | 0.895 | 0.24 |
| class | Vascular | 15 | 0.895 | 0.24 |
| class | Vascular | 15 | 0.896 | 0.24 |
| class | Vascular | 15 | 0.898 | 0.233 |
| class | Vascular | 15 | 0.898 | 0.244 |
| class | Vascular | 15 | 0.898 | 0.247 |
| class | Vascular | 15 | 0.898 | 0.241 |
| class | Vascular | 15 | 0.899 | 0.246 |
| class | Vascular | 15 | 0.901 | 0.238 |
| class | Vascular | 15 | 0.901 | 0.232 |
| class | Vascular | 15 | 0.901 | 0.241 |
| class | Vascular | 15 | 0.901 | 0.241 |
| class | Vascular | 15 | 0.902 | 0.241 |
| class | Vascular | 15 | 0.902 | 0.248 |
| class | Vascular | 15 | 0.902 | 0.241 |
| class | Vascular | 15 | 0.903 | 0.242 |
| class | Vascular | 15 | 0.904 | 0.237 |
| class | Vascular | 15 | 0.904 | 0.243 |
| class | Vascular | 15 | 0.904 | 0.247 |
| class | Vascular | 15 | 0.905 | 0.233 |
| class | Vascular | 15 | 0.906 | 0.242 |
| class | Vascular | 15 | 0.906 | 0.243 |
| class | Vascular | 15 | 0.906 | 0.242 |
| class | Vascular | 15 | 0.906 | 0.242 |
| class | Vascular | 15 | 0.906 | 0.244 |
| class | Vascular | 15 | 0.906 | 0.245 |
| class | Vascular | 15 | 0.907 | 0.243 |
| class | Vascular | 15 | 0.907 | 0.245 |
| class | Vascular | 15 | 0.907 | 0.243 |
| class | Vascular | 15 | 0.908 | 0.242 |
| class | Vascular | 15 | 0.908 | 0.236 |
| class | Vascular | 15 | 0.909 | 0.243 |
| class | Vascular | 15 | 0.909 | 0.243 |
| class | Vascular | 15 | 0.909 | 0.222 |
| class | Vascular | 15 | 0.909 | 0.243 |
| class | Vascular | 15 | 0.909 | 0.247 |
| class | Vascular | 15 | 0.91 | 0.243 |
| class | Vascular | 15 | 0.91 | 0.245 |
| class | Vascular | 15 | 0.91 | 0.238 |
| class | Vascular | 15 | 0.91 | 0.243 |
| class | Vascular | 15 | 0.91 | 0.237 |
| class | Vascular | 15 | 0.911 | 0.248 |
| class | Vascular | 15 | 0.912 | 0.246 |
| class | Vascular | 15 | 0.913 | 0.249 |
| class | Vascular | 15 | 0.914 | 0.249 |
| class | Vascular | 15 | 0.914 | 0.248 |
| class | Vascular | 15 | 0.915 | 0.248 |
| class | Vascular | 15 | 0.915 | 0.25 |
| class | Vascular | 15 | 0.915 | 0.25 |
| class | Vascular | 15 | 0.915 | 0.25 |
| class | Vascular | 15 | 0.916 | 0.223 |
| class | Vascular | 15 | 0.916 | 0.25 |
| class | Vascular | 15 | 0.916 | 0.247 |
| class | Vascular | 15 | 0.917 | 0.24 |
| class | Vascular | 15 | 0.917 | 0.247 |
| class | Vascular | 15 | 0.917 | 0.245 |
| class | Vascular | 15 | 0.918 | 0.249 |
| class | Vascular | 15 | 0.919 | 0.247 |
| class | Vascular | 15 | 0.921 | 0.242 |

**subclass — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| subclass | L5 ET | 11 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | T Cell | 2 | 0.0 | 0.0 |
| subclass | PAX6 | 8 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | Endothelial | 14 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | SNCG | 9 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | VLMC | 6 | 0.0 | 0.0 |
| subclass | SMC | 7 | 0.006 | 0.016 |
| subclass | Endothelial | 14 | 0.017 | 0.03 |
| subclass | VLMC | 6 | 0.019 | 0.045 |
| subclass | VLMC | 6 | 0.019 | 0.045 |
| subclass | VLMC | 6 | 0.019 | 0.045 |
| subclass | T Cell | 2 | 0.022 | 0.031 |
| subclass | Chandelier | 10 | 0.028 | 0.055 |
| subclass | VLMC | 6 | 0.031 | 0.054 |
| subclass | VLMC | 6 | 0.082 | 0.131 |
| subclass | Pericyte | 9 | 0.11 | 0.111 |
| subclass | VLMC | 6 | 0.129 | 0.125 |
| subclass | L5/6 NP | 12 | 0.148 | 0.139 |
| subclass | VLMC | 6 | 0.156 | 0.152 |
| subclass | VLMC | 6 | 0.167 | 0.408 |
| subclass | Pericyte | 9 | 0.184 | 0.151 |
| subclass | Endothelial | 14 | 0.187 | 0.282 |
| subclass | Endothelial | 14 | 0.211 | 0.283 |
| subclass | Endothelial | 14 | 0.249 | 0.184 |
| subclass | Pericyte | 9 | 0.272 | 0.224 |
| subclass | OPC | 15 | 0.354 | 0.191 |
| subclass | L2/3-6 IT | 13 | 0.368 | 0.124 |
| subclass | OPC | 15 | 0.381 | 0.166 |
| subclass | Pericyte | 9 | 0.414 | 0.224 |
| subclass | VIP | 12 | 0.422 | 0.104 |
| subclass | Microglia | 16 | 0.441 | 0.117 |
| subclass | L5 ET | 11 | 0.443 | 0.442 |
| subclass | Endothelial | 14 | 0.446 | 0.331 |
| subclass | L5 ET | 11 | 0.448 | 0.434 |
| subclass | Pericyte | 9 | 0.448 | 0.332 |
| subclass | Endothelial | 14 | 0.451 | 0.305 |
| subclass | L5 ET | 11 | 0.458 | 0.445 |
| subclass | L5 ET | 11 | 0.463 | 0.455 |
| subclass | L5 ET | 11 | 0.464 | 0.452 |
| subclass | L5 ET | 11 | 0.469 | 0.458 |
| subclass | L5 ET | 11 | 0.47 | 0.456 |
| subclass | L5 ET | 11 | 0.47 | 0.456 |
| subclass | L5 ET | 11 | 0.47 | 0.458 |
| subclass | OPC | 15 | 0.47 | 0.261 |
| subclass | Endothelial | 14 | 0.473 | 0.346 |
| subclass | L5 ET | 11 | 0.473 | 0.461 |
| subclass | L5 ET | 11 | 0.473 | 0.461 |
| subclass | L5 ET | 11 | 0.473 | 0.461 |
| subclass | L5 ET | 11 | 0.473 | 0.462 |
| subclass | L5 ET | 11 | 0.474 | 0.454 |
| subclass | L5 ET | 11 | 0.476 | 0.458 |
| subclass | L5 ET | 11 | 0.477 | 0.466 |
| subclass | L5 ET | 11 | 0.477 | 0.464 |
| subclass | L5 ET | 11 | 0.477 | 0.464 |
| subclass | L5 ET | 11 | 0.477 | 0.45 |
| subclass | L5 ET | 11 | 0.478 | 0.463 |
| subclass | L5 ET | 11 | 0.478 | 0.462 |
| subclass | L5 ET | 11 | 0.479 | 0.461 |
| subclass | L5 ET | 11 | 0.479 | 0.463 |
| subclass | L5 ET | 11 | 0.479 | 0.442 |
| subclass | L5 ET | 11 | 0.48 | 0.454 |
| subclass | L5 ET | 11 | 0.48 | 0.452 |
| subclass | Endothelial | 14 | 0.481 | 0.301 |
| subclass | L5 ET | 11 | 0.481 | 0.46 |
| subclass | L5 ET | 11 | 0.481 | 0.466 |
| subclass | L5 ET | 11 | 0.481 | 0.466 |
| subclass | L5 ET | 11 | 0.482 | 0.465 |
| subclass | L5 ET | 11 | 0.482 | 0.465 |
| subclass | L5 ET | 11 | 0.483 | 0.462 |
| subclass | L5 ET | 11 | 0.483 | 0.464 |
| subclass | L5 ET | 11 | 0.484 | 0.463 |
| subclass | L5 ET | 11 | 0.484 | 0.457 |
| subclass | L5 ET | 11 | 0.484 | 0.448 |
| subclass | L5 ET | 11 | 0.487 | 0.474 |
| subclass | L2/3-6 IT | 13 | 0.487 | 0.118 |
| subclass | L5 ET | 11 | 0.489 | 0.458 |
| subclass | L5 ET | 11 | 0.491 | 0.47 |
| subclass | L5 ET | 11 | 0.491 | 0.45 |
| subclass | L5 ET | 11 | 0.493 | 0.481 |
| subclass | L5 ET | 11 | 0.495 | 0.473 |
| subclass | L5 ET | 11 | 0.498 | 0.475 |
| subclass | L5 ET | 11 | 0.499 | 0.449 |
| subclass | L5 ET | 11 | 0.5 | 0.449 |
| subclass | L5 ET | 11 | 0.5 | 0.473 |
| subclass | VLMC | 6 | 0.502 | 0.282 |
| subclass | L5 ET | 11 | 0.503 | 0.47 |
| subclass | L5 ET | 11 | 0.505 | 0.468 |
| subclass | L5 ET | 11 | 0.505 | 0.468 |
| subclass | L5 ET | 11 | 0.508 | 0.465 |
| subclass | L5 ET | 11 | 0.509 | 0.464 |
| subclass | OPC | 15 | 0.51 | 0.21 |
| subclass | L5 ET | 11 | 0.51 | 0.438 |
| subclass | Pericyte | 9 | 0.511 | 0.278 |
| subclass | L5 ET | 11 | 0.512 | 0.462 |
| subclass | L5 ET | 11 | 0.512 | 0.441 |
| subclass | L5 ET | 11 | 0.513 | 0.464 |
| subclass | L5 ET | 11 | 0.515 | 0.443 |
| subclass | L5 ET | 11 | 0.516 | 0.458 |
| subclass | L5 ET | 11 | 0.516 | 0.458 |
| subclass | L5 ET | 11 | 0.517 | 0.459 |
| subclass | L5 ET | 11 | 0.518 | 0.447 |
| subclass | L5 ET | 11 | 0.518 | 0.454 |
| subclass | L5 ET | 11 | 0.519 | 0.456 |
| subclass | L5 ET | 11 | 0.519 | 0.455 |
| subclass | L5 ET | 11 | 0.52 | 0.464 |
| subclass | L5 ET | 11 | 0.521 | 0.455 |
| subclass | L5 ET | 11 | 0.522 | 0.449 |
| subclass | L5 ET | 11 | 0.523 | 0.448 |
| subclass | VLMC | 6 | 0.523 | 0.269 |
| subclass | L5 ET | 11 | 0.525 | 0.467 |
| subclass | L5 ET | 11 | 0.526 | 0.456 |
| subclass | L5 ET | 11 | 0.527 | 0.448 |
| subclass | L5 ET | 11 | 0.53 | 0.445 |
| subclass | L5 ET | 11 | 0.531 | 0.45 |
| subclass | L5 ET | 11 | 0.536 | 0.45 |
| subclass | L5 ET | 11 | 0.537 | 0.445 |
| subclass | L5 ET | 11 | 0.54 | 0.447 |
| subclass | SMC | 7 | 0.541 | 0.334 |
| subclass | L5 ET | 11 | 0.549 | 0.443 |
| subclass | L5 ET | 11 | 0.549 | 0.444 |
| subclass | L5 ET | 11 | 0.556 | 0.448 |
| subclass | L5 ET | 11 | 0.559 | 0.43 |
| subclass | L5 ET | 11 | 0.559 | 0.441 |
| subclass | Endothelial | 14 | 0.563 | 0.367 |
| subclass | Endothelial | 14 | 0.563 | 0.351 |
| subclass | Endothelial | 14 | 0.563 | 0.336 |
| subclass | SMC | 7 | 0.565 | 0.329 |
| subclass | OPC | 15 | 0.569 | 0.205 |
| subclass | L5 ET | 11 | 0.572 | 0.406 |
| subclass | VLMC | 6 | 0.572 | 0.24 |
| subclass | L5 ET | 11 | 0.575 | 0.457 |
| subclass | L6b | 11 | 0.585 | 0.167 |
| subclass | SMC | 7 | 0.586 | 0.434 |
| subclass | VLMC | 6 | 0.586 | 0.323 |
| subclass | Endothelial | 14 | 0.589 | 0.371 |
| subclass | L5 ET | 11 | 0.589 | 0.46 |
| subclass | OPC | 15 | 0.59 | 0.177 |
| subclass | L6b | 11 | 0.59 | 0.105 |
| subclass | L5 ET | 11 | 0.593 | 0.455 |
| subclass | L5 ET | 11 | 0.595 | 0.451 |
| subclass | VLMC | 6 | 0.597 | 0.377 |
| subclass | L5 ET | 11 | 0.598 | 0.399 |
| subclass | L5 ET | 11 | 0.601 | 0.407 |
| subclass | L5 ET | 11 | 0.603 | 0.439 |
| subclass | L5 ET | 11 | 0.604 | 0.398 |
| subclass | SMC | 7 | 0.604 | 0.369 |
| subclass | Astrocyte | 16 | 0.612 | 0.217 |
| subclass | Microglia | 16 | 0.612 | 0.228 |
| subclass | VLMC | 6 | 0.615 | 0.236 |
| subclass | Endothelial | 14 | 0.617 | 0.408 |
| subclass | Microglia | 16 | 0.618 | 0.229 |
| subclass | L5 ET | 11 | 0.622 | 0.435 |
| subclass | L6 CT | 11 | 0.623 | 0.254 |
| subclass | L5 ET | 11 | 0.626 | 0.438 |
| subclass | L6b | 11 | 0.628 | 0.194 |
| subclass | Endothelial | 14 | 0.628 | 0.4 |
| subclass | L2/3-6 IT | 13 | 0.63 | 0.084 |
| subclass | L2/3-6 IT | 13 | 0.631 | 0.054 |
| subclass | L6 CT | 11 | 0.631 | 0.253 |
| subclass | Endothelial | 14 | 0.631 | 0.338 |
| subclass | Microglia | 16 | 0.631 | 0.175 |
| subclass | L6b | 11 | 0.634 | 0.227 |
| subclass | Microglia | 16 | 0.635 | 0.252 |
| subclass | Endothelial | 14 | 0.635 | 0.406 |
| subclass | L5 ET | 11 | 0.636 | 0.422 |
| subclass | L6b | 11 | 0.636 | 0.194 |
| subclass | Endothelial | 14 | 0.639 | 0.402 |
| subclass | L5 ET | 11 | 0.64 | 0.427 |
| subclass | L5 ET | 11 | 0.645 | 0.417 |
| subclass | L6b | 11 | 0.646 | 0.203 |
| subclass | Oligodendrocyte | 16 | 0.649 | 0.201 |
| subclass | L6 CT | 11 | 0.649 | 0.241 |
| subclass | SNCG | 9 | 0.651 | 0.223 |
| subclass | L5 ET | 11 | 0.652 | 0.419 |
| subclass | Pericyte | 9 | 0.654 | 0.228 |
| subclass | Endothelial | 14 | 0.654 | 0.393 |
| subclass | L6b | 11 | 0.655 | 0.235 |
| subclass | L6b | 11 | 0.657 | 0.177 |
| subclass | Endothelial | 14 | 0.659 | 0.338 |
| subclass | SMC | 7 | 0.66 | 0.376 |
| subclass | VLMC | 6 | 0.662 | 0.294 |
| subclass | L5 ET | 11 | 0.665 | 0.39 |
| subclass | Microglia | 16 | 0.665 | 0.165 |
| subclass | L2/3-6 IT | 13 | 0.666 | 0.102 |
| subclass | L6b | 11 | 0.667 | 0.225 |
| subclass | L6 CT | 11 | 0.668 | 0.252 |
| subclass | L6 CT | 11 | 0.671 | 0.262 |
| subclass | Endothelial | 14 | 0.671 | 0.415 |
| subclass | L6 CT | 11 | 0.673 | 0.254 |
| subclass | L5 ET | 11 | 0.673 | 0.4 |
| subclass | L6 CT | 11 | 0.673 | 0.283 |
| subclass | L5 ET | 11 | 0.675 | 0.407 |
| subclass | L6 CT | 11 | 0.68 | 0.263 |
| subclass | L6b | 11 | 0.682 | 0.173 |
| subclass | Endothelial | 14 | 0.682 | 0.371 |
| subclass | Endothelial | 14 | 0.684 | 0.373 |
| subclass | Microglia | 16 | 0.684 | 0.167 |
| subclass | L6 CT | 11 | 0.686 | 0.253 |
| subclass | Endothelial | 14 | 0.688 | 0.355 |
| subclass | L6 CT | 11 | 0.688 | 0.261 |
| subclass | L6 CT | 11 | 0.689 | 0.267 |
| subclass | L6b | 11 | 0.69 | 0.204 |
| subclass | Endothelial | 14 | 0.69 | 0.357 |
| subclass | Endothelial | 14 | 0.692 | 0.375 |
| subclass | L6 CT | 11 | 0.693 | 0.261 |
| subclass | L6 CT | 11 | 0.693 | 0.271 |
| subclass | Endothelial | 14 | 0.694 | 0.366 |
| subclass | L6 CT | 11 | 0.694 | 0.264 |
| subclass | Endothelial | 14 | 0.694 | 0.383 |
| subclass | Endothelial | 14 | 0.695 | 0.366 |
| subclass | L6b | 11 | 0.697 | 0.098 |
| subclass | PAX6 | 8 | 0.698 | 0.134 |
| subclass | L6 CT | 11 | 0.698 | 0.263 |
| subclass | L6 CT | 11 | 0.699 | 0.258 |
| subclass | L6 CT | 11 | 0.699 | 0.267 |
| subclass | L2/3-6 IT | 13 | 0.702 | 0.049 |
| subclass | Endothelial | 14 | 0.703 | 0.359 |
| subclass | Microglia | 16 | 0.703 | 0.247 |
| subclass | Pericyte | 9 | 0.703 | 0.232 |
| subclass | Microglia | 16 | 0.703 | 0.214 |
| subclass | Microglia | 16 | 0.704 | 0.182 |
| subclass | SST | 13 | 0.705 | 0.122 |
| subclass | L6 CT | 11 | 0.706 | 0.264 |
| subclass | Microglia | 16 | 0.709 | 0.189 |
| subclass | L6 CT | 11 | 0.71 | 0.264 |
| subclass | SMC | 7 | 0.71 | 0.247 |
| subclass | Endothelial | 14 | 0.712 | 0.371 |
| subclass | L6 CT | 11 | 0.713 | 0.258 |
| subclass | Endothelial | 14 | 0.714 | 0.351 |
| subclass | L6b | 11 | 0.715 | 0.221 |
| subclass | Microglia | 16 | 0.716 | 0.183 |
| subclass | L6 CT | 11 | 0.717 | 0.262 |
| subclass | L6 CT | 11 | 0.72 | 0.26 |
| subclass | L6 CT | 11 | 0.721 | 0.267 |
| subclass | SNCG | 9 | 0.722 | 0.196 |
| subclass | Pericyte | 9 | 0.722 | 0.179 |
| subclass | L6 CT | 11 | 0.722 | 0.263 |
| subclass | L6 CT | 11 | 0.723 | 0.262 |
| subclass | L6b | 11 | 0.723 | 0.132 |
| subclass | Endothelial | 14 | 0.724 | 0.346 |
| subclass | Endothelial | 14 | 0.725 | 0.369 |
| subclass | Pericyte | 9 | 0.726 | 0.211 |
| subclass | L6 CT | 11 | 0.726 | 0.257 |
| subclass | L6 CT | 11 | 0.727 | 0.252 |
| subclass | L6 CT | 11 | 0.728 | 0.26 |
| subclass | L6b | 11 | 0.729 | 0.159 |
| subclass | PVALB | 13 | 0.73 | 0.248 |
| subclass | SNCG | 9 | 0.73 | 0.179 |
| subclass | Endothelial | 14 | 0.731 | 0.372 |
| subclass | L2/3-6 IT | 13 | 0.731 | 0.06 |
| subclass | Endothelial | 14 | 0.732 | 0.377 |
| subclass | Endothelial | 14 | 0.733 | 0.373 |
| subclass | SMC | 7 | 0.733 | 0.406 |
| subclass | L6 CT | 11 | 0.736 | 0.269 |
| subclass | SNCG | 9 | 0.738 | 0.21 |
| subclass | Endothelial | 14 | 0.738 | 0.378 |
| subclass | SNCG | 9 | 0.739 | 0.195 |
| subclass | Endothelial | 14 | 0.739 | 0.366 |
| subclass | Endothelial | 14 | 0.741 | 0.378 |
| subclass | PVALB | 13 | 0.741 | 0.247 |
| subclass | SNCG | 9 | 0.741 | 0.199 |
| subclass | Endothelial | 14 | 0.742 | 0.364 |
| subclass | Endothelial | 14 | 0.742 | 0.362 |
| subclass | L6b | 11 | 0.743 | 0.234 |
| subclass | SNCG | 9 | 0.744 | 0.208 |
| subclass | L6b | 11 | 0.744 | 0.143 |
| subclass | Endothelial | 14 | 0.744 | 0.357 |
| subclass | Endothelial | 14 | 0.744 | 0.369 |
| subclass | L2/3-6 IT | 13 | 0.745 | 0.04 |
| subclass | Endothelial | 14 | 0.745 | 0.375 |
| subclass | Endothelial | 14 | 0.745 | 0.354 |
| subclass | Endothelial | 14 | 0.745 | 0.346 |
| subclass | L6 CT | 11 | 0.745 | 0.274 |
| subclass | L6 CT | 11 | 0.745 | 0.267 |
| subclass | L2/3-6 IT | 13 | 0.746 | 0.082 |
| subclass | Endothelial | 14 | 0.746 | 0.363 |
| subclass | Endothelial | 14 | 0.746 | 0.375 |
| subclass | Endothelial | 14 | 0.747 | 0.365 |
| subclass | L6 CT | 11 | 0.747 | 0.237 |
| subclass | Endothelial | 14 | 0.748 | 0.346 |
| subclass | L2/3-6 IT | 13 | 0.748 | 0.062 |
| subclass | SMC | 7 | 0.748 | 0.251 |
| subclass | Endothelial | 14 | 0.75 | 0.366 |
| subclass | Endothelial | 14 | 0.75 | 0.375 |
| subclass | SNCG | 9 | 0.75 | 0.204 |
| subclass | Endothelial | 14 | 0.751 | 0.361 |
| subclass | L6 CT | 11 | 0.751 | 0.271 |
| subclass | Endothelial | 14 | 0.751 | 0.375 |
| subclass | Endothelial | 14 | 0.754 | 0.367 |
| subclass | Pericyte | 9 | 0.754 | 0.21 |
| subclass | Endothelial | 14 | 0.754 | 0.358 |
| subclass | PVALB | 13 | 0.755 | 0.244 |
| subclass | Endothelial | 14 | 0.756 | 0.358 |
| subclass | L6 CT | 11 | 0.757 | 0.263 |
| subclass | VLMC | 6 | 0.757 | 0.303 |
| subclass | L6 CT | 11 | 0.757 | 0.265 |
| subclass | Endothelial | 14 | 0.757 | 0.365 |
| subclass | Endothelial | 14 | 0.757 | 0.359 |
| subclass | Endothelial | 14 | 0.758 | 0.365 |
| subclass | Endothelial | 14 | 0.758 | 0.353 |
| subclass | SMC | 7 | 0.758 | 0.252 |
| subclass | L6 CT | 11 | 0.759 | 0.265 |
| subclass | Endothelial | 14 | 0.759 | 0.346 |
| subclass | SNCG | 9 | 0.76 | 0.2 |
| subclass | Endothelial | 14 | 0.76 | 0.342 |
| subclass | Pericyte | 9 | 0.76 | 0.217 |
| subclass | Endothelial | 14 | 0.761 | 0.355 |
| subclass | Endothelial | 14 | 0.761 | 0.33 |
| subclass | SMC | 7 | 0.763 | 0.247 |
| subclass | Endothelial | 14 | 0.764 | 0.354 |
| subclass | Endothelial | 14 | 0.764 | 0.343 |
| subclass | Endothelial | 14 | 0.765 | 0.351 |
| subclass | Endothelial | 14 | 0.766 | 0.354 |
| subclass | Endothelial | 14 | 0.766 | 0.354 |
| subclass | Endothelial | 14 | 0.767 | 0.353 |
| subclass | Endothelial | 14 | 0.767 | 0.346 |
| subclass | Endothelial | 14 | 0.768 | 0.346 |
| subclass | L6 CT | 11 | 0.768 | 0.267 |
| subclass | L6 CT | 11 | 0.768 | 0.265 |
| subclass | VLMC | 6 | 0.768 | 0.259 |
| subclass | L6 CT | 11 | 0.768 | 0.264 |
| subclass | L5/6 NP | 12 | 0.769 | 0.323 |
| subclass | L5/6 NP | 12 | 0.769 | 0.327 |
| subclass | L6 CT | 11 | 0.769 | 0.27 |
| subclass | Endothelial | 14 | 0.769 | 0.334 |
| subclass | L6 CT | 11 | 0.771 | 0.226 |
| subclass | Endothelial | 14 | 0.771 | 0.345 |
| subclass | L6 CT | 11 | 0.772 | 0.274 |
| subclass | L6 CT | 11 | 0.772 | 0.274 |
| subclass | Endothelial | 14 | 0.774 | 0.345 |
| subclass | L5/6 NP | 12 | 0.775 | 0.325 |
| subclass | L5/6 NP | 12 | 0.775 | 0.325 |
| subclass | L6 CT | 11 | 0.775 | 0.241 |
| subclass | SMC | 7 | 0.776 | 0.266 |
| subclass | L6 CT | 11 | 0.777 | 0.272 |
| subclass | PVALB | 13 | 0.777 | 0.25 |
| subclass | Endothelial | 14 | 0.779 | 0.339 |
| subclass | PVALB | 13 | 0.779 | 0.262 |
| subclass | PVALB | 13 | 0.78 | 0.265 |
| subclass | L6 CT | 11 | 0.78 | 0.245 |
| subclass | L6 CT | 11 | 0.781 | 0.269 |
| subclass | Endothelial | 14 | 0.781 | 0.334 |
| subclass | VLMC | 6 | 0.781 | 0.272 |
| subclass | Endothelial | 14 | 0.781 | 0.343 |
| subclass | PVALB | 13 | 0.783 | 0.256 |
| subclass | L6 CT | 11 | 0.784 | 0.274 |
| subclass | Endothelial | 14 | 0.784 | 0.339 |
| subclass | Endothelial | 14 | 0.784 | 0.337 |
| subclass | L6 CT | 11 | 0.784 | 0.268 |
| subclass | L6 CT | 11 | 0.784 | 0.274 |
| subclass | Endothelial | 14 | 0.784 | 0.341 |
| subclass | Endothelial | 14 | 0.784 | 0.339 |
| subclass | Endothelial | 14 | 0.784 | 0.344 |
| subclass | L6 CT | 11 | 0.785 | 0.283 |
| subclass | Endothelial | 14 | 0.786 | 0.335 |
| subclass | Endothelial | 14 | 0.786 | 0.343 |
| subclass | L6 CT | 11 | 0.786 | 0.249 |
| subclass | L6 CT | 11 | 0.787 | 0.271 |
| subclass | VLMC | 6 | 0.787 | 0.252 |
| subclass | Endothelial | 14 | 0.787 | 0.338 |
| subclass | L6 CT | 11 | 0.787 | 0.275 |
| subclass | PVALB | 13 | 0.788 | 0.261 |
| subclass | PVALB | 13 | 0.789 | 0.246 |
| subclass | L6 CT | 11 | 0.789 | 0.279 |
| subclass | L6 CT | 11 | 0.789 | 0.274 |
| subclass | L6 CT | 11 | 0.79 | 0.275 |
| subclass | L5/6 NP | 12 | 0.79 | 0.332 |
| subclass | PVALB | 13 | 0.791 | 0.266 |
| subclass | L5/6 NP | 12 | 0.792 | 0.333 |
| subclass | VLMC | 6 | 0.792 | 0.267 |
| subclass | L6 CT | 11 | 0.792 | 0.278 |
| subclass | L5/6 NP | 12 | 0.792 | 0.333 |
| subclass | PVALB | 13 | 0.792 | 0.258 |
| subclass | L6 CT | 11 | 0.792 | 0.271 |
| subclass | L6 CT | 11 | 0.792 | 0.279 |
| subclass | VLMC | 6 | 0.793 | 0.266 |
| subclass | L6 CT | 11 | 0.793 | 0.278 |
| subclass | L6 CT | 11 | 0.793 | 0.272 |
| subclass | L6 CT | 11 | 0.794 | 0.273 |
| subclass | L6 CT | 11 | 0.795 | 0.278 |
| subclass | L6 CT | 11 | 0.795 | 0.278 |
| subclass | L5/6 NP | 12 | 0.795 | 0.335 |
| subclass | L6 CT | 11 | 0.796 | 0.276 |
| subclass | L6 CT | 11 | 0.796 | 0.274 |
| subclass | L6 CT | 11 | 0.796 | 0.278 |
| subclass | PVALB | 13 | 0.796 | 0.253 |
| subclass | L6 CT | 11 | 0.796 | 0.275 |
| subclass | L6 CT | 11 | 0.797 | 0.278 |
| subclass | L6 CT | 11 | 0.797 | 0.278 |
| subclass | L6 CT | 11 | 0.797 | 0.28 |
| subclass | L6 CT | 11 | 0.798 | 0.278 |
| subclass | L6 CT | 11 | 0.798 | 0.262 |
| subclass | L6 CT | 11 | 0.798 | 0.282 |
| subclass | L6 CT | 11 | 0.799 | 0.262 |
| subclass | VLMC | 6 | 0.8 | 0.221 |
| subclass | L6 CT | 11 | 0.8 | 0.275 |
| subclass | PVALB | 13 | 0.8 | 0.261 |
| subclass | PVALB | 13 | 0.8 | 0.255 |
| subclass | PVALB | 13 | 0.801 | 0.26 |
| subclass | VLMC | 6 | 0.801 | 0.225 |
| subclass | PVALB | 13 | 0.802 | 0.259 |
| subclass | SMC | 7 | 0.802 | 0.244 |
| subclass | PVALB | 13 | 0.802 | 0.263 |
| subclass | VLMC | 6 | 0.802 | 0.222 |
| subclass | L6 CT | 11 | 0.802 | 0.256 |
| subclass | L5/6 NP | 12 | 0.802 | 0.334 |
| subclass | L5/6 NP | 12 | 0.802 | 0.334 |
| subclass | L6 CT | 11 | 0.802 | 0.251 |
| subclass | L5/6 NP | 12 | 0.802 | 0.334 |
| subclass | L5/6 NP | 12 | 0.802 | 0.334 |
| subclass | PVALB | 13 | 0.802 | 0.262 |
| subclass | PVALB | 13 | 0.803 | 0.252 |
| subclass | PVALB | 13 | 0.803 | 0.26 |
| subclass | VLMC | 6 | 0.803 | 0.243 |
| subclass | L5/6 NP | 12 | 0.803 | 0.334 |
| subclass | L5/6 NP | 12 | 0.803 | 0.334 |
| subclass | L6 CT | 11 | 0.803 | 0.237 |
| subclass | L6 CT | 11 | 0.804 | 0.238 |
| subclass | L6 CT | 11 | 0.804 | 0.236 |
| subclass | L5/6 NP | 12 | 0.804 | 0.335 |
| subclass | L6 CT | 11 | 0.804 | 0.239 |
| subclass | L6 CT | 11 | 0.804 | 0.282 |
| subclass | OPC | 15 | 0.805 | 0.258 |
| subclass | L5/6 NP | 12 | 0.805 | 0.335 |
| subclass | L5/6 NP | 12 | 0.805 | 0.335 |
| subclass | L6 CT | 11 | 0.805 | 0.236 |
| subclass | L6 CT | 11 | 0.806 | 0.212 |
| subclass | L5/6 NP | 12 | 0.806 | 0.335 |
| subclass | L5/6 NP | 12 | 0.806 | 0.335 |
| subclass | L5/6 NP | 12 | 0.806 | 0.336 |
| subclass | L6 CT | 11 | 0.806 | 0.279 |
| subclass | L5/6 NP | 12 | 0.806 | 0.336 |
| subclass | PVALB | 13 | 0.807 | 0.257 |
| subclass | L6 CT | 11 | 0.807 | 0.276 |
| subclass | L6 CT | 11 | 0.807 | 0.224 |
| subclass | PVALB | 13 | 0.807 | 0.256 |
| subclass | PVALB | 13 | 0.808 | 0.263 |
| subclass | PVALB | 13 | 0.808 | 0.264 |
| subclass | L6 CT | 11 | 0.809 | 0.28 |
| subclass | PVALB | 13 | 0.809 | 0.263 |
| subclass | PVALB | 13 | 0.809 | 0.262 |
| subclass | PVALB | 13 | 0.81 | 0.263 |
| subclass | PVALB | 13 | 0.81 | 0.267 |
| subclass | PAX6 | 8 | 0.81 | 0.216 |
| subclass | L6 CT | 11 | 0.81 | 0.28 |
| subclass | VLMC | 6 | 0.81 | 0.229 |
| subclass | L5/6 NP | 12 | 0.811 | 0.336 |
| subclass | PVALB | 13 | 0.812 | 0.258 |
| subclass | L6 CT | 11 | 0.812 | 0.285 |
| subclass | VLMC | 6 | 0.813 | 0.225 |
| subclass | L6 CT | 11 | 0.813 | 0.275 |
| subclass | L6 CT | 11 | 0.813 | 0.215 |
| subclass | L5/6 NP | 12 | 0.813 | 0.337 |
| subclass | L6 CT | 11 | 0.813 | 0.263 |
| subclass | L5/6 NP | 12 | 0.814 | 0.337 |
| subclass | L5/6 NP | 12 | 0.814 | 0.337 |
| subclass | L5/6 NP | 12 | 0.814 | 0.337 |
| subclass | L5/6 NP | 12 | 0.814 | 0.337 |
| subclass | VLMC | 6 | 0.816 | 0.236 |
| subclass | PVALB | 13 | 0.816 | 0.265 |
| subclass | VLMC | 6 | 0.816 | 0.233 |
| subclass | PVALB | 13 | 0.816 | 0.263 |
| subclass | VLMC | 6 | 0.818 | 0.25 |
| subclass | L6 CT | 11 | 0.818 | 0.277 |
| subclass | L6 CT | 11 | 0.819 | 0.235 |
| subclass | VLMC | 6 | 0.819 | 0.238 |
| subclass | PVALB | 13 | 0.819 | 0.265 |
| subclass | L5/6 NP | 12 | 0.819 | 0.344 |
| subclass | VLMC | 6 | 0.82 | 0.205 |
| subclass | L5/6 NP | 12 | 0.82 | 0.344 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | L5/6 NP | 12 | 0.82 | 0.343 |
| subclass | PVALB | 13 | 0.82 | 0.262 |
| subclass | PAX6 | 8 | 0.82 | 0.218 |
| subclass | VLMC | 6 | 0.82 | 0.218 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | Pericyte | 9 | 0.821 | 0.232 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.341 |
| subclass | PVALB | 13 | 0.821 | 0.267 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.821 | 0.34 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | PVALB | 13 | 0.822 | 0.263 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | L5/6 NP | 12 | 0.822 | 0.341 |
| subclass | PVALB | 13 | 0.823 | 0.267 |
| subclass | L5/6 NP | 12 | 0.823 | 0.337 |
| subclass | PVALB | 13 | 0.823 | 0.256 |
| subclass | L5/6 NP | 12 | 0.824 | 0.337 |
| subclass | L5/6 NP | 12 | 0.824 | 0.337 |
| subclass | PVALB | 13 | 0.824 | 0.265 |
| subclass | PVALB | 13 | 0.824 | 0.261 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | L5/6 NP | 12 | 0.824 | 0.338 |
| subclass | Pericyte | 9 | 0.825 | 0.209 |
| subclass | PVALB | 13 | 0.825 | 0.262 |
| subclass | L5/6 NP | 12 | 0.827 | 0.341 |
| subclass | VLMC | 6 | 0.828 | 0.214 |
| subclass | Microglia | 16 | 0.829 | 0.22 |
| subclass | L5/6 NP | 12 | 0.829 | 0.339 |
| subclass | L5/6 NP | 12 | 0.829 | 0.337 |
| subclass | PVALB | 13 | 0.829 | 0.264 |
| subclass | PVALB | 13 | 0.829 | 0.262 |
| subclass | PVALB | 13 | 0.829 | 0.266 |
| subclass | PVALB | 13 | 0.83 | 0.265 |
| subclass | L5/6 NP | 12 | 0.83 | 0.336 |
| subclass | PVALB | 13 | 0.83 | 0.262 |
| subclass | L5/6 NP | 12 | 0.83 | 0.336 |
| subclass | L5/6 NP | 12 | 0.831 | 0.336 |
| subclass | L5/6 NP | 12 | 0.831 | 0.336 |
| subclass | VLMC | 6 | 0.831 | 0.225 |
| subclass | VLMC | 6 | 0.831 | 0.205 |
| subclass | L5/6 NP | 12 | 0.831 | 0.335 |
| subclass | L5/6 NP | 12 | 0.831 | 0.335 |
| subclass | L5/6 NP | 12 | 0.831 | 0.335 |
| subclass | L5/6 NP | 12 | 0.831 | 0.335 |
| subclass | PVALB | 13 | 0.831 | 0.263 |
| subclass | L5/6 NP | 12 | 0.831 | 0.335 |
| subclass | L6 CT | 11 | 0.833 | 0.234 |
| subclass | VLMC | 6 | 0.833 | 0.216 |
| subclass | PVALB | 13 | 0.833 | 0.262 |
| subclass | PVALB | 13 | 0.834 | 0.263 |
| subclass | VLMC | 6 | 0.834 | 0.219 |
| subclass | VLMC | 6 | 0.834 | 0.209 |
| subclass | PVALB | 13 | 0.835 | 0.264 |
| subclass | PVALB | 13 | 0.836 | 0.264 |
| subclass | VLMC | 6 | 0.836 | 0.215 |
| subclass | PVALB | 13 | 0.837 | 0.265 |
| subclass | Endothelial | 14 | 0.838 | 0.243 |
| subclass | VLMC | 6 | 0.839 | 0.201 |
| subclass | PVALB | 13 | 0.839 | 0.266 |
| subclass | Endothelial | 14 | 0.84 | 0.246 |
| subclass | Endothelial | 14 | 0.84 | 0.256 |
| subclass | L6 CT | 11 | 0.841 | 0.217 |
| subclass | Endothelial | 14 | 0.847 | 0.252 |
| subclass | PVALB | 13 | 0.849 | 0.202 |
| subclass | Endothelial | 14 | 0.849 | 0.258 |
| subclass | Endothelial | 14 | 0.851 | 0.252 |
| subclass | Endothelial | 14 | 0.852 | 0.251 |
| subclass | PVALB | 13 | 0.853 | 0.202 |
| subclass | Endothelial | 14 | 0.854 | 0.258 |
| subclass | VLMC | 6 | 0.857 | 0.234 |
| subclass | OPC | 15 | 0.859 | 0.245 |
| subclass | Endothelial | 14 | 0.861 | 0.247 |
| subclass | Endothelial | 14 | 0.867 | 0.253 |
| subclass | Endothelial | 14 | 0.869 | 0.247 |

## Pareto-Optimal Configurations (full table)

| key | method | method_display | reference | subsample_ref | mean_f1 | total_duration_hrs | total_memory_gb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| global | scvi_knn | scVI kNN | Dissection AnG | 500 | 0.982 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Dissection ACC | 500 | 0.954 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Dissection DFC | 500 | 0.906 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Dissection A1 | 500 | 0.984 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Dissection S1 | 500 | 0.985 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Dissection V1 | 500 | 0.982 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Human MC SMART-seq | 500 | 0.94 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Single-nucleus transcriptome data … | 500 | 0.977 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | SEA-AD DLPFC | 500 | 0.971 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | SEA-AD MTG | 500 | 0.98 | 0.064 | 1.84 |
| global | scvi_knn | scVI kNN | Whole cortex | 500 | 0.973 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Dissection AnG | 500 | 0.99 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Dissection ACC | 500 | 0.989 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Dissection DFC | 500 | 0.939 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Dissection A1 | 500 | 0.987 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Dissection S1 | 500 | 0.988 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Dissection V1 | 500 | 0.988 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Human MC SMART-seq | 500 | 0.984 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Single-nucleus transcriptome data … | 500 | 0.989 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | SEA-AD DLPFC | 500 | 0.99 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | SEA-AD MTG | 500 | 0.989 | 0.064 | 1.84 |
| global | scvi_rf | scVI RF | Whole cortex | 500 | 0.99 | 0.064 | 1.84 |
| global | seurat | Seurat | Dissection V1 | 100 | 0.99 | 0.097 | 2.509 |
| family | scvi_knn | scVI kNN | Dissection AnG | 500 | 0.977 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Dissection ACC | 500 | 0.969 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Dissection DFC | 500 | 0.783 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Dissection A1 | 500 | 0.977 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Dissection S1 | 500 | 0.978 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Dissection V1 | 500 | 0.976 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Human MC SMART-seq | 500 | 0.941 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Single-nucleus transcriptome data … | 500 | 0.942 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | SEA-AD DLPFC | 500 | 0.978 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | SEA-AD MTG | 500 | 0.98 | 0.064 | 1.84 |
| family | scvi_knn | scVI kNN | Whole cortex | 500 | 0.947 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Dissection AnG | 500 | 0.983 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Dissection ACC | 500 | 0.98 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Dissection DFC | 500 | 0.888 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Dissection A1 | 500 | 0.977 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Dissection S1 | 500 | 0.981 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Dissection V1 | 500 | 0.977 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Human MC SMART-seq | 500 | 0.963 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Single-nucleus transcriptome data … | 500 | 0.93 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | SEA-AD DLPFC | 500 | 0.983 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | SEA-AD MTG | 500 | 0.982 | 0.064 | 1.84 |
| family | scvi_rf | scVI RF | Whole cortex | 500 | 0.963 | 0.064 | 1.84 |
| family | seurat | Seurat | Dissection AnG | 50 | 0.984 | 0.545 | 1.564 |
| family | seurat | Seurat | Dissection AnG | 100 | 0.983 | 0.097 | 2.509 |
| family | seurat | Seurat | Dissection A1 | 100 | 0.984 | 0.097 | 2.509 |
| class | scvi_knn | scVI kNN | Dissection AnG | 500 | 0.931 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Dissection ACC | 500 | 0.908 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Dissection DFC | 500 | 0.808 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Dissection A1 | 500 | 0.927 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Dissection S1 | 500 | 0.933 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Dissection V1 | 500 | 0.925 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Human MC SMART-seq | 500 | 0.853 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Single-nucleus transcriptome data … | 500 | 0.912 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | SEA-AD DLPFC | 500 | 0.927 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | SEA-AD MTG | 500 | 0.932 | 0.064 | 1.84 |
| class | scvi_knn | scVI kNN | Whole cortex | 500 | 0.911 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Dissection AnG | 500 | 0.938 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Dissection ACC | 500 | 0.938 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Dissection DFC | 500 | 0.87 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Dissection A1 | 500 | 0.933 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Dissection S1 | 500 | 0.936 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Dissection V1 | 500 | 0.928 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Human MC SMART-seq | 500 | 0.898 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Single-nucleus transcriptome data … | 500 | 0.9 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | SEA-AD DLPFC | 500 | 0.945 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | SEA-AD MTG | 500 | 0.942 | 0.064 | 1.84 |
| class | scvi_rf | scVI RF | Whole cortex | 500 | 0.929 | 0.064 | 1.84 |
| class | seurat | Seurat | Dissection ACC | 500 | 0.945 | 0.132 | 8.609 |
| class | seurat | Seurat | Dissection A1 | 500 | 0.945 | 0.132 | 8.609 |
| class | seurat | Seurat | Dissection S1 | 500 | 0.945 | 0.132 | 8.609 |
| class | seurat | Seurat | SEA-AD DLPFC | 100 | 0.945 | 0.097 | 2.509 |
| subclass | scvi_knn | scVI kNN | Dissection AnG | 500 | 0.915 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Dissection ACC | 500 | 0.902 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Dissection DFC | 500 | 0.806 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Dissection A1 | 500 | 0.912 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Dissection S1 | 500 | 0.918 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Dissection V1 | 500 | 0.91 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Human MC SMART-seq | 500 | 0.865 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Single-nucleus transcriptome data … | 500 | 0.892 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | SEA-AD DLPFC | 500 | 0.915 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | SEA-AD MTG | 500 | 0.919 | 0.064 | 1.84 |
| subclass | scvi_knn | scVI kNN | Whole cortex | 500 | 0.891 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Dissection AnG | 500 | 0.92 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Dissection ACC | 500 | 0.92 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Dissection DFC | 500 | 0.859 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Dissection A1 | 500 | 0.913 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Dissection S1 | 500 | 0.917 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Dissection V1 | 500 | 0.911 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Human MC SMART-seq | 500 | 0.9 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Single-nucleus transcriptome data … | 500 | 0.879 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | SEA-AD DLPFC | 500 | 0.926 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | SEA-AD MTG | 500 | 0.922 | 0.064 | 1.84 |
| subclass | scvi_rf | scVI RF | Whole cortex | 500 | 0.904 | 0.064 | 1.84 |
| subclass | seurat | Seurat | SEA-AD DLPFC | 100 | 0.929 | 0.097 | 2.509 |
| subclass | seurat | Seurat | SEA-AD MTG | 100 | 0.928 | 0.097 | 2.509 |

## Reference Cell-Type Coverage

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


---
