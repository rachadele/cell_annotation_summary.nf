# Cell-Type Annotation Benchmarking: Raw Tables

Companion to `summary.md`. Full per-cell-type matrices, Pareto configs, reference coverage, pairwise contrasts.

---

# mus_musculus

## Per-Cell-Type Cutoff Sensitivity (full tables)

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

**Global low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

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

**Family low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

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

**Class low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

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

**Subclass low-F1 cell types (F1 < 0.5 @ cutoff=0), precision/recall across cutoffs:**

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

## Study Variance — Full Hard-Label Tables

_See summary.md → Study Variance for the per-label worst-case summary._

**global — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| global | Neural stem cell | 2 | 0.072 | 0.102 |
| global | Neural stem cell | 2 | 0.077 | 0.066 |
| global | Neural stem cell | 2 | 0.289 | 0.004 |
| global | Neural stem cell | 2 | 0.302 | 0.125 |
| global | Neural stem cell | 2 | 0.325 | 0.11 |
| global | Neural stem cell | 2 | 0.328 | 0.161 |
| global | Neural stem cell | 2 | 0.337 | 0.11 |
| global | Neural stem cell | 2 | 0.337 | 0.106 |
| global | Neural stem cell | 2 | 0.372 | 0.13 |
| global | Neural stem cell | 2 | 0.408 | 0.186 |
| global | Neural stem cell | 2 | 0.41 | 0.101 |
| global | Neural stem cell | 2 | 0.441 | 0.17 |
| global | Neural stem cell | 2 | 0.452 | 0.125 |
| global | Neural stem cell | 2 | 0.452 | 0.163 |
| global | Neural stem cell | 2 | 0.48 | 0.091 |
| global | Neural stem cell | 2 | 0.514 | 0.092 |
| global | Neural stem cell | 2 | 0.55 | 0.196 |
| global | Neural stem cell | 2 | 0.555 | 0.159 |
| global | Neuron | 6 | 0.672 | 0.332 |
| global | Neuron | 6 | 0.72 | 0.404 |
| global | Neuron | 6 | 0.75 | 0.291 |
| global | Neuron | 6 | 0.758 | 0.287 |
| global | Neuron | 6 | 0.768 | 0.294 |
| global | Neuron | 6 | 0.769 | 0.35 |
| global | Neuron | 6 | 0.783 | 0.306 |
| global | Neuron | 6 | 0.793 | 0.288 |
| global | Neuron | 6 | 0.798 | 0.226 |
| global | Neuron | 6 | 0.803 | 0.277 |
| global | Neuron | 6 | 0.804 | 0.309 |
| global | Neuron | 6 | 0.827 | 0.248 |
| global | Neuron | 6 | 0.828 | 0.249 |
| global | Non-neuron | 7 | 0.834 | 0.235 |
| global | Neuron | 6 | 0.836 | 0.238 |
| global | Neuron | 6 | 0.837 | 0.244 |
| global | Neuron | 6 | 0.838 | 0.242 |
| global | Neuron | 6 | 0.843 | 0.227 |
| global | Neuron | 6 | 0.847 | 0.224 |
| global | Neuron | 6 | 0.847 | 0.222 |

**family — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| family | OPC | 6 | 0.0 | 0.0 |
| family | OPC | 6 | 0.0 | 0.0 |
| family | OPC | 6 | 0.012 | 0.03 |
| family | OPC | 6 | 0.021 | 0.045 |
| family | Neural stem cell | 2 | 0.072 | 0.102 |
| family | Neural stem cell | 2 | 0.077 | 0.066 |
| family | OPC | 6 | 0.156 | 0.216 |
| family | OPC | 6 | 0.199 | 0.167 |
| family | OPC | 6 | 0.243 | 0.294 |
| family | OPC | 6 | 0.268 | 0.289 |
| family | OPC | 6 | 0.277 | 0.289 |
| family | Neural stem cell | 2 | 0.289 | 0.004 |
| family | Neural stem cell | 2 | 0.302 | 0.125 |
| family | Neural stem cell | 2 | 0.325 | 0.11 |
| family | Neural stem cell | 2 | 0.328 | 0.161 |
| family | Neural stem cell | 2 | 0.337 | 0.11 |
| family | Neural stem cell | 2 | 0.337 | 0.106 |
| family | Neural stem cell | 2 | 0.372 | 0.13 |
| family | Neural stem cell | 2 | 0.408 | 0.186 |
| family | Neural stem cell | 2 | 0.41 | 0.101 |
| family | Neural stem cell | 2 | 0.441 | 0.17 |
| family | Neural stem cell | 2 | 0.452 | 0.125 |
| family | Neural stem cell | 2 | 0.452 | 0.163 |
| family | Neural stem cell | 2 | 0.48 | 0.091 |
| family | Neural stem cell | 2 | 0.514 | 0.092 |
| family | Oligodendrocyte | 6 | 0.522 | 0.238 |
| family | Neural stem cell | 2 | 0.55 | 0.196 |
| family | Neural stem cell | 2 | 0.555 | 0.159 |
| family | Oligodendrocyte | 6 | 0.593 | 0.164 |
| family | GABAergic | 4 | 0.628 | 0.26 |
| family | Glutamatergic | 6 | 0.628 | 0.392 |
| family | Oligodendrocyte | 6 | 0.634 | 0.256 |
| family | Glutamatergic | 6 | 0.665 | 0.478 |
| family | Glutamatergic | 6 | 0.686 | 0.414 |
| family | Oligodendrocyte | 6 | 0.689 | 0.117 |
| family | Glutamatergic | 6 | 0.694 | 0.461 |
| family | Glutamatergic | 6 | 0.696 | 0.367 |
| family | Vascular | 6 | 0.698 | 0.296 |
| family | Glutamatergic | 6 | 0.699 | 0.418 |
| family | Glutamatergic | 6 | 0.705 | 0.422 |
| family | Glutamatergic | 6 | 0.707 | 0.427 |
| family | Glutamatergic | 6 | 0.721 | 0.404 |
| family | Glutamatergic | 6 | 0.723 | 0.403 |
| family | GABAergic | 4 | 0.725 | 0.222 |
| family | Glutamatergic | 6 | 0.726 | 0.423 |
| family | GABAergic | 4 | 0.737 | 0.143 |
| family | Glutamatergic | 6 | 0.738 | 0.383 |
| family | Glutamatergic | 6 | 0.738 | 0.382 |
| family | Glutamatergic | 6 | 0.74 | 0.372 |
| family | Glutamatergic | 6 | 0.741 | 0.388 |
| family | Glutamatergic | 6 | 0.743 | 0.38 |
| family | GABAergic | 4 | 0.746 | 0.141 |
| family | Glutamatergic | 6 | 0.754 | 0.361 |
| family | Glutamatergic | 6 | 0.756 | 0.364 |
| family | Glutamatergic | 6 | 0.757 | 0.359 |
| family | Glutamatergic | 6 | 0.758 | 0.359 |
| family | Glutamatergic | 6 | 0.759 | 0.368 |
| family | Glutamatergic | 6 | 0.76 | 0.367 |
| family | Glutamatergic | 6 | 0.765 | 0.364 |
| family | Glutamatergic | 6 | 0.767 | 0.344 |
| family | CNS macrophage | 6 | 0.772 | 0.333 |
| family | Glutamatergic | 6 | 0.778 | 0.34 |
| family | Glutamatergic | 6 | 0.797 | 0.299 |
| family | Glutamatergic | 6 | 0.799 | 0.314 |
| family | Glutamatergic | 6 | 0.802 | 0.3 |
| family | Glutamatergic | 6 | 0.803 | 0.29 |
| family | GABAergic | 4 | 0.807 | 0.307 |
| family | Glutamatergic | 6 | 0.81 | 0.269 |
| family | Glutamatergic | 6 | 0.826 | 0.263 |
| family | Oligodendrocyte | 6 | 0.844 | 0.229 |
| family | Glutamatergic | 6 | 0.845 | 0.235 |
| family | Glutamatergic | 6 | 0.852 | 0.222 |
| family | Glutamatergic | 6 | 0.855 | 0.219 |

**class — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Cajal-Retzius cell | 2 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | OPC | 6 | 0.0 | 0.0 |
| class | OPC | 6 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Microglia | 6 | 0.0 | 0.0 |
| class | Macrophage | 2 | 0.006 | 0.009 |
| class | Hippocampal neuron | 1 | 0.007 | 0.0 |
| class | Microglia | 6 | 0.009 | 0.023 |
| class | OPC | 6 | 0.012 | 0.03 |
| class | Microglia | 6 | 0.013 | 0.032 |
| class | Macrophage | 2 | 0.014 | 0.02 |
| class | Microglia | 6 | 0.02 | 0.04 |
| class | OPC | 6 | 0.021 | 0.045 |
| class | Cajal-Retzius cell | 2 | 0.028 | 0.039 |
| class | Microglia | 6 | 0.03 | 0.045 |
| class | Cajal-Retzius cell | 2 | 0.037 | 0.052 |
| class | Cajal-Retzius cell | 2 | 0.056 | 0.079 |
| class | Neural stem cell | 2 | 0.072 | 0.102 |
| class | Neural stem cell | 2 | 0.077 | 0.066 |
| class | Macrophage | 2 | 0.104 | 0.049 |
| class | Macrophage | 2 | 0.146 | 0.116 |
| class | OPC | 6 | 0.156 | 0.216 |
| class | Macrophage | 2 | 0.162 | 0.078 |
| class | Macrophage | 2 | 0.174 | 0.054 |
| class | Macrophage | 2 | 0.175 | 0.1 |
| class | Microglia | 6 | 0.179 | 0.332 |
| class | Macrophage | 2 | 0.18 | 0.08 |
| class | Macrophage | 2 | 0.181 | 0.054 |
| class | Macrophage | 2 | 0.185 | 0.114 |
| class | OPC | 6 | 0.199 | 0.167 |
| class | Macrophage | 2 | 0.208 | 0.103 |
| class | Macrophage | 2 | 0.211 | 0.078 |
| class | Macrophage | 2 | 0.214 | 0.02 |
| class | Macrophage | 2 | 0.221 | 0.072 |
| class | Macrophage | 2 | 0.223 | 0.086 |
| class | Macrophage | 2 | 0.223 | 0.104 |
| class | Macrophage | 2 | 0.225 | 0.088 |
| class | Macrophage | 2 | 0.228 | 0.085 |
| class | Macrophage | 2 | 0.229 | 0.084 |
| class | Macrophage | 2 | 0.23 | 0.095 |
| class | Macrophage | 2 | 0.231 | 0.086 |
| class | Macrophage | 2 | 0.234 | 0.081 |
| class | Macrophage | 2 | 0.235 | 0.097 |
| class | Macrophage | 2 | 0.235 | 0.082 |
| class | Macrophage | 2 | 0.237 | 0.098 |
| class | Macrophage | 2 | 0.238 | 0.085 |
| class | Macrophage | 2 | 0.239 | 0.088 |
| class | OPC | 6 | 0.243 | 0.294 |
| class | Macrophage | 2 | 0.244 | 0.106 |
| class | Macrophage | 2 | 0.244 | 0.097 |
| class | Macrophage | 2 | 0.248 | 0.107 |
| class | Macrophage | 2 | 0.249 | 0.095 |
| class | Macrophage | 2 | 0.249 | 0.099 |
| class | Cajal-Retzius cell | 2 | 0.25 | 0.354 |
| class | Cajal-Retzius cell | 2 | 0.25 | 0.354 |
| class | Microglia | 6 | 0.251 | 0.408 |
| class | Macrophage | 2 | 0.256 | 0.087 |
| class | Macrophage | 2 | 0.26 | 0.085 |
| class | Macrophage | 2 | 0.262 | 0.091 |
| class | Macrophage | 2 | 0.263 | 0.09 |
| class | OPC | 6 | 0.268 | 0.289 |
| class | OPC | 6 | 0.277 | 0.289 |
| class | Cajal-Retzius cell | 2 | 0.287 | 0.301 |
| class | Cajal-Retzius cell | 2 | 0.287 | 0.301 |
| class | Cajal-Retzius cell | 2 | 0.287 | 0.301 |
| class | Neural stem cell | 2 | 0.289 | 0.004 |
| class | Neural stem cell | 2 | 0.302 | 0.125 |
| class | Neural stem cell | 2 | 0.325 | 0.11 |
| class | Neural stem cell | 2 | 0.328 | 0.161 |
| class | Cajal-Retzius cell | 2 | 0.331 | 0.238 |
| class | Neural stem cell | 2 | 0.337 | 0.11 |
| class | Neural stem cell | 2 | 0.337 | 0.106 |
| class | Cajal-Retzius cell | 2 | 0.37 | 0.183 |
| class | Cajal-Retzius cell | 2 | 0.37 | 0.183 |
| class | Neural stem cell | 2 | 0.372 | 0.13 |
| class | Cajal-Retzius cell | 2 | 0.387 | 0.16 |
| class | Neural stem cell | 2 | 0.408 | 0.186 |
| class | Neural stem cell | 2 | 0.41 | 0.101 |
| class | Cajal-Retzius cell | 2 | 0.426 | 0.105 |
| class | Neural stem cell | 2 | 0.441 | 0.17 |
| class | Neural stem cell | 2 | 0.452 | 0.125 |
| class | Neural stem cell | 2 | 0.452 | 0.163 |
| class | Microglia | 6 | 0.459 | 0.393 |
| class | Neural stem cell | 2 | 0.48 | 0.091 |
| class | Neural stem cell | 2 | 0.514 | 0.092 |
| class | Oligodendrocyte | 6 | 0.522 | 0.238 |
| class | Cajal-Retzius cell | 2 | 0.537 | 0.655 |
| class | Neural stem cell | 2 | 0.55 | 0.196 |
| class | Neural stem cell | 2 | 0.555 | 0.159 |
| class | Cajal-Retzius cell | 2 | 0.565 | 0.615 |
| class | Microglia | 6 | 0.574 | 0.46 |
| class | Oligodendrocyte | 6 | 0.593 | 0.164 |
| class | Microglia | 6 | 0.614 | 0.48 |
| class | Cajal-Retzius cell | 2 | 0.62 | 0.537 |
| class | Microglia | 6 | 0.628 | 0.489 |
| class | Oligodendrocyte | 6 | 0.634 | 0.256 |
| class | Cajal-Retzius cell | 2 | 0.637 | 0.513 |
| class | Cajal-Retzius cell | 2 | 0.676 | 0.458 |
| class | Oligodendrocyte | 6 | 0.689 | 0.117 |
| class | Cajal-Retzius cell | 2 | 0.693 | 0.435 |
| class | Vascular | 6 | 0.698 | 0.296 |
| class | Cajal-Retzius cell | 2 | 0.713 | 0.406 |
| class | Cajal-Retzius cell | 2 | 0.748 | 0.356 |
| class | Cajal-Retzius cell | 2 | 0.748 | 0.356 |
| class | Cajal-Retzius cell | 2 | 0.767 | 0.33 |
| class | Cajal-Retzius cell | 2 | 0.769 | 0.327 |
| class | Cajal-Retzius cell | 2 | 0.841 | 0.225 |
| class | Cajal-Retzius cell | 2 | 0.841 | 0.225 |
| class | Oligodendrocyte | 6 | 0.844 | 0.229 |

**subclass — full hard-label table (one row per config):**

| key | label | n_studies | mean_f1 | std_f1 |
| --- | --- | --- | --- | --- |
| subclass | Pericyte | 1 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | CA1-ProS | 1 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | Microglia | 6 | 0.0 | 0.0 |
| subclass | CA3 | 1 | 0.0 | 0.0 |
| subclass | DG | 1 | 0.0 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.0 | 0.0 |
| subclass | OPC | 6 | 0.0 | 0.0 |
| subclass | OPC | 6 | 0.0 | 0.0 |
| subclass | Macrophage | 2 | 0.006 | 0.009 |
| subclass | Microglia | 6 | 0.009 | 0.023 |
| subclass | OPC | 6 | 0.012 | 0.03 |
| subclass | Microglia | 6 | 0.013 | 0.032 |
| subclass | Macrophage | 2 | 0.014 | 0.02 |
| subclass | Microglia | 6 | 0.02 | 0.04 |
| subclass | OPC | 6 | 0.021 | 0.045 |
| subclass | Cajal-Retzius cell | 2 | 0.028 | 0.039 |
| subclass | Microglia | 6 | 0.03 | 0.045 |
| subclass | Cajal-Retzius cell | 2 | 0.037 | 0.052 |
| subclass | Cajal-Retzius cell | 2 | 0.056 | 0.079 |
| subclass | Neural stem cell | 2 | 0.072 | 0.102 |
| subclass | Neural stem cell | 2 | 0.077 | 0.066 |
| subclass | Macrophage | 2 | 0.104 | 0.049 |
| subclass | CA1-ProS | 1 | 0.113 | 0.0 |
| subclass | Macrophage | 2 | 0.146 | 0.116 |
| subclass | OPC | 6 | 0.156 | 0.216 |
| subclass | Macrophage | 2 | 0.162 | 0.078 |
| subclass | Macrophage | 2 | 0.174 | 0.054 |
| subclass | Macrophage | 2 | 0.175 | 0.1 |
| subclass | Microglia | 6 | 0.179 | 0.332 |
| subclass | Macrophage | 2 | 0.18 | 0.08 |
| subclass | Macrophage | 2 | 0.181 | 0.054 |
| subclass | Macrophage | 2 | 0.185 | 0.114 |
| subclass | OPC | 6 | 0.199 | 0.167 |
| subclass | Macrophage | 2 | 0.208 | 0.103 |
| subclass | Macrophage | 2 | 0.211 | 0.078 |
| subclass | Macrophage | 2 | 0.214 | 0.02 |
| subclass | Macrophage | 2 | 0.221 | 0.072 |
| subclass | Macrophage | 2 | 0.223 | 0.104 |
| subclass | Macrophage | 2 | 0.223 | 0.086 |
| subclass | Macrophage | 2 | 0.225 | 0.088 |
| subclass | Macrophage | 2 | 0.228 | 0.085 |
| subclass | Macrophage | 2 | 0.229 | 0.084 |
| subclass | Macrophage | 2 | 0.23 | 0.095 |
| subclass | Macrophage | 2 | 0.231 | 0.086 |
| subclass | Macrophage | 2 | 0.232 | 0.097 |
| subclass | Macrophage | 2 | 0.234 | 0.081 |
| subclass | Macrophage | 2 | 0.235 | 0.097 |
| subclass | Macrophage | 2 | 0.235 | 0.082 |
| subclass | Macrophage | 2 | 0.236 | 0.087 |
| subclass | Macrophage | 2 | 0.237 | 0.086 |
| subclass | Macrophage | 2 | 0.238 | 0.085 |
| subclass | Macrophage | 2 | 0.239 | 0.092 |
| subclass | Macrophage | 2 | 0.24 | 0.101 |
| subclass | OPC | 6 | 0.243 | 0.294 |
| subclass | Macrophage | 2 | 0.243 | 0.077 |
| subclass | Macrophage | 2 | 0.246 | 0.079 |
| subclass | Macrophage | 2 | 0.247 | 0.092 |
| subclass | Macrophage | 2 | 0.247 | 0.106 |
| subclass | Macrophage | 2 | 0.247 | 0.08 |
| subclass | Macrophage | 2 | 0.247 | 0.08 |
| subclass | Cajal-Retzius cell | 2 | 0.25 | 0.354 |
| subclass | Cajal-Retzius cell | 2 | 0.25 | 0.354 |
| subclass | Microglia | 6 | 0.251 | 0.408 |
| subclass | OPC | 6 | 0.268 | 0.289 |
| subclass | OPC | 6 | 0.277 | 0.289 |
| subclass | Cajal-Retzius cell | 2 | 0.287 | 0.301 |
| subclass | Cajal-Retzius cell | 2 | 0.287 | 0.301 |
| subclass | Cajal-Retzius cell | 2 | 0.287 | 0.301 |
| subclass | Neural stem cell | 2 | 0.289 | 0.004 |
| subclass | Neural stem cell | 2 | 0.302 | 0.125 |
| subclass | Neural stem cell | 2 | 0.325 | 0.11 |
| subclass | Neural stem cell | 2 | 0.328 | 0.161 |
| subclass | CA1-ProS | 1 | 0.329 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.331 | 0.238 |
| subclass | Neural stem cell | 2 | 0.337 | 0.11 |
| subclass | Neural stem cell | 2 | 0.337 | 0.106 |
| subclass | Cajal-Retzius cell | 2 | 0.37 | 0.183 |
| subclass | Cajal-Retzius cell | 2 | 0.37 | 0.183 |
| subclass | Neural stem cell | 2 | 0.372 | 0.13 |
| subclass | Cajal-Retzius cell | 2 | 0.387 | 0.16 |
| subclass | Neural stem cell | 2 | 0.408 | 0.186 |
| subclass | Neural stem cell | 2 | 0.41 | 0.101 |
| subclass | Cajal-Retzius cell | 2 | 0.426 | 0.105 |
| subclass | Neural stem cell | 2 | 0.441 | 0.17 |
| subclass | Neural stem cell | 2 | 0.452 | 0.125 |
| subclass | Neural stem cell | 2 | 0.452 | 0.163 |
| subclass | Microglia | 6 | 0.459 | 0.393 |
| subclass | CA1-ProS | 1 | 0.472 | 0.0 |
| subclass | CA3 | 1 | 0.473 | 0.0 |
| subclass | Neural stem cell | 2 | 0.48 | 0.091 |
| subclass | Pericyte | 1 | 0.5 | 0.0 |
| subclass | Pericyte | 1 | 0.5 | 0.0 |
| subclass | Neural stem cell | 2 | 0.514 | 0.092 |
| subclass | Oligodendrocyte | 6 | 0.522 | 0.238 |
| subclass | Cajal-Retzius cell | 2 | 0.537 | 0.655 |
| subclass | CA3 | 1 | 0.549 | 0.0 |
| subclass | CA3 | 1 | 0.55 | 0.0 |
| subclass | Neural stem cell | 2 | 0.55 | 0.196 |
| subclass | CA3 | 1 | 0.552 | 0.0 |
| subclass | Neural stem cell | 2 | 0.555 | 0.159 |
| subclass | Cajal-Retzius cell | 2 | 0.565 | 0.615 |
| subclass | CA3 | 1 | 0.572 | 0.0 |
| subclass | Microglia | 6 | 0.574 | 0.46 |
| subclass | CA3 | 1 | 0.575 | 0.0 |
| subclass | CA3 | 1 | 0.581 | 0.0 |
| subclass | CA1-ProS | 1 | 0.582 | 0.0 |
| subclass | Oligodendrocyte | 6 | 0.593 | 0.164 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | Pericyte | 1 | 0.6 | 0.0 |
| subclass | CA1-ProS | 1 | 0.61 | 0.0 |
| subclass | Microglia | 6 | 0.614 | 0.48 |
| subclass | CA1-ProS | 1 | 0.617 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.62 | 0.537 |
| subclass | CA3 | 1 | 0.626 | 0.0 |
| subclass | Microglia | 6 | 0.628 | 0.489 |
| subclass | CA3 | 1 | 0.63 | 0.0 |
| subclass | Oligodendrocyte | 6 | 0.634 | 0.256 |
| subclass | Cajal-Retzius cell | 2 | 0.637 | 0.513 |
| subclass | CA1-ProS | 1 | 0.64 | 0.0 |
| subclass | CA3 | 1 | 0.643 | 0.0 |
| subclass | CA3 | 1 | 0.651 | 0.0 |
| subclass | CA1-ProS | 1 | 0.66 | 0.0 |
| subclass | CA1-ProS | 1 | 0.669 | 0.0 |
| subclass | CA1-ProS | 1 | 0.67 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.676 | 0.458 |
| subclass | CA1-ProS | 1 | 0.677 | 0.0 |
| subclass | CA3 | 1 | 0.677 | 0.0 |
| subclass | DG | 1 | 0.677 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.683 | 0.448 |
| subclass | CA3 | 1 | 0.684 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.685 | 0.445 |
| subclass | Oligodendrocyte | 6 | 0.689 | 0.117 |
| subclass | CA1-ProS | 1 | 0.706 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.73 | 0.382 |
| subclass | CA3 | 1 | 0.73 | 0.0 |
| subclass | CA3 | 1 | 0.731 | 0.0 |
| subclass | CA3 | 1 | 0.732 | 0.0 |
| subclass | CA1-ProS | 1 | 0.737 | 0.0 |
| subclass | CA3 | 1 | 0.74 | 0.0 |
| subclass | CA1-ProS | 1 | 0.741 | 0.0 |
| subclass | CA1-ProS | 1 | 0.741 | 0.0 |
| subclass | CA1-ProS | 1 | 0.745 | 0.0 |
| subclass | CA1-ProS | 1 | 0.747 | 0.0 |
| subclass | Cajal-Retzius cell | 2 | 0.748 | 0.356 |
| subclass | Cajal-Retzius cell | 2 | 0.748 | 0.356 |
| subclass | Cajal-Retzius cell | 2 | 0.767 | 0.33 |
| subclass | Endothelial | 6 | 0.798 | 0.254 |
| subclass | Cajal-Retzius cell | 2 | 0.841 | 0.225 |
| subclass | Cajal-Retzius cell | 2 | 0.841 | 0.225 |
| subclass | Oligodendrocyte | 6 | 0.844 | 0.229 |
| subclass | Cajal-Retzius cell | 2 | 0.848 | 0.215 |

## Pareto-Optimal Configurations (full table)

| key | method | method_display | reference | subsample_ref | mean_f1 | total_duration_hrs | total_memory_gb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| global | scvi_knn | scVI kNN | Motor cortex | 100 | 0.82 | 0.053 | 1.101 |
| global | scvi_knn | scVI kNN | Cortical+Hipp. 10x | 100 | 0.849 | 0.053 | 1.101 |
| global | scvi_knn | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.797 | 0.053 | 1.101 |
| global | scvi_knn | scVI kNN | Whole cortex | 100 | 0.823 | 0.053 | 1.101 |
| global | scvi_rf | scVI RF | Motor cortex | 100 | 0.783 | 0.053 | 1.101 |
| global | scvi_rf | scVI RF | Cortical+Hipp. 10x | 100 | 0.828 | 0.053 | 1.101 |
| global | scvi_rf | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.765 | 0.053 | 1.101 |
| global | scvi_rf | scVI RF | Whole cortex | 100 | 0.824 | 0.053 | 1.101 |
| global | seurat | Seurat | Cortical+Hipp. 10x | 50 | 0.896 | 0.096 | 2.175 |
| global | seurat | Seurat | Cortical+Hipp. 10x | 100 | 0.897 | 0.102 | 3.15 |
| family | scvi_knn | scVI kNN | Motor cortex | 100 | 0.87 | 0.053 | 1.101 |
| family | scvi_knn | scVI kNN | Cortical+Hipp. 10x | 100 | 0.893 | 0.053 | 1.101 |
| family | scvi_knn | scVI kNN | Cortical+Hipp. 10x | 500 | 0.896 | 0.056 | 1.101 |
| family | scvi_knn | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.861 | 0.053 | 1.101 |
| family | scvi_knn | scVI kNN | Whole cortex | 100 | 0.778 | 0.053 | 1.101 |
| family | scvi_rf | scVI RF | Motor cortex | 100 | 0.847 | 0.053 | 1.101 |
| family | scvi_rf | scVI RF | Cortical+Hipp. 10x | 100 | 0.88 | 0.053 | 1.101 |
| family | scvi_rf | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.761 | 0.053 | 1.101 |
| family | scvi_rf | scVI RF | Whole cortex | 100 | 0.755 | 0.053 | 1.101 |
| family | seurat | Seurat | Cortical+Hipp. 10x | 50 | 0.904 | 0.096 | 2.175 |
| family | seurat | Seurat | Cortical+Hipp. 10x | 100 | 0.908 | 0.102 | 3.15 |
| family | seurat | Seurat | Cortical+Hipp. 10x | 500 | 0.908 | 0.173 | 10.45 |
| class | scvi_knn | scVI kNN | Motor cortex | 100 | 0.642 | 0.053 | 1.101 |
| class | scvi_knn | scVI kNN | Cortical+Hipp. 10x | 100 | 0.816 | 0.053 | 1.101 |
| class | scvi_knn | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.768 | 0.053 | 1.101 |
| class | scvi_knn | scVI kNN | Whole cortex | 100 | 0.593 | 0.053 | 1.101 |
| class | scvi_rf | scVI RF | Motor cortex | 100 | 0.621 | 0.053 | 1.101 |
| class | scvi_rf | scVI RF | Cortical+Hipp. 10x | 100 | 0.799 | 0.053 | 1.101 |
| class | scvi_rf | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.683 | 0.053 | 1.101 |
| class | scvi_rf | scVI RF | Whole cortex | 100 | 0.566 | 0.053 | 1.101 |
| class | seurat | Seurat | Cortical+Hipp. 10x | 50 | 0.822 | 0.096 | 2.175 |
| class | seurat | Seurat | Cortical+Hipp. 10x | 100 | 0.828 | 0.102 | 3.15 |
| subclass | scvi_knn | scVI kNN | Motor cortex | 100 | 0.641 | 0.053 | 1.101 |
| subclass | scvi_knn | scVI kNN | Cortical+Hipp. 10x | 100 | 0.806 | 0.053 | 1.101 |
| subclass | scvi_knn | scVI kNN | Cortical+Hipp. SSv4 | 100 | 0.776 | 0.053 | 1.101 |
| subclass | scvi_knn | scVI kNN | Whole cortex | 100 | 0.593 | 0.053 | 1.101 |
| subclass | scvi_rf | scVI RF | Motor cortex | 100 | 0.62 | 0.053 | 1.101 |
| subclass | scvi_rf | scVI RF | Cortical+Hipp. 10x | 100 | 0.786 | 0.053 | 1.101 |
| subclass | scvi_rf | scVI RF | Cortical+Hipp. SSv4 | 100 | 0.674 | 0.053 | 1.101 |
| subclass | scvi_rf | scVI RF | Whole cortex | 100 | 0.56 | 0.053 | 1.101 |
| subclass | seurat | Seurat | Cortical+Hipp. 10x | 50 | 0.831 | 0.096 | 2.175 |

## Reference Cell-Type Coverage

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


---
