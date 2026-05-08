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

## Method Pairwise Contrasts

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


---
