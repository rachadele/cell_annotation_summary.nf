# Cell-Type Annotation Benchmarking: Results Summary (Old Pipeline)

> WARNING: Old pipeline results (scVI monolithic + Seurat). No ref_support=0 filtering. Per-cell-type cutoff sensitivity tables unavailable. Compare with new pipeline results before drawing conclusions.

Generated from: `/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2024-07-01/mus_musculus_main_branch/100/dataset_id/SCT/gap_false/`

Bulky raw tables: see `summary_tables.md`.

---

## mus_musculus_main_branch

**Organism:** mus_musculus  
**Model formula:** `macro f1 ~ reference + method + cutoff + subsample ref + treatment state + method:cutoff + reference:method`  
**Pipeline:** old (scvi + seurat)

### Study Cohort

| study | treatment | sex | Region | Samples | Cells | Subclasses |
| --- | --- | --- | --- | --- | --- | --- |
| GSE124952 | cocaine, saline, None | male | core of nucleus accumbens | 15 | 1500 | 7 |
| GSE181021.2 | None, Setd1a CRISPR-Cas9 | male | prefrontal cortex | 4 | 400 | 7 |
| GSE185454 | Veh - CFC, HDACi - CFC | nan | hippocampus (DG) | 4 | 400 | 9 |
| GSE199460.2 | nan | nan | brain | 2 | 198 | 1 |
| GSE214244.1 | nan | male | entorhinal cortex | 3 | 300 | 8 |
| GSE247339.1 | T4, sham, TBI | male | Ammon's horn | 21 | 2089 | 10 |
| GSE247339.2 | sham, TBI, T4 | male | cerebral cortex | 20 | 1993 | 10 |

### Method Performance (model-adjusted marginal means)

| key | seurat | scvi |
| --- | --- | --- |
| global | 0.893 [0.791–0.949] | 0.944 [0.884–0.974] |
| family | 0.816 [0.715–0.887] | 0.875 [0.799–0.926] |
| class | 0.726 [0.570–0.840] | 0.785 [0.647–0.879] |
| subclass | 0.724 [0.584–0.831] | 0.781 [0.655–0.869] |

### Method Pairwise Contrasts

| key | contrast | odds.ratio | p.value |
| --- | --- | --- | --- |
| global | seurat / scvi | 0.498 | < 1e-128 |
| family | seurat / scvi | 0.632 | < 1e-118 |
| class | seurat / scvi | 0.724 | < 1e-77 |
| subclass | seurat / scvi | 0.739 | < 1e-63 |

### Cutoff Sensitivity (method × cutoff EMMs)

| key | cutoff | scvi | seurat |
| --- | --- | --- | --- |
| global | 0.0 | 0.923 | 0.892 |
| global | 0.05 | 0.906 | 0.889 |
| global | 0.1 | 0.887 | 0.885 |
| global | 0.15 | 0.863 | 0.882 |
| global | 0.2 | 0.836 | 0.878 |
| global | 0.25 | 0.804 | 0.875 |
| global | 0.5 | 0.585 | 0.855 |
| global | 0.75 | 0.325 | 0.833 |
| family | 0.0 | 0.853 | 0.811 |
| family | 0.05 | 0.83 | 0.808 |
| family | 0.1 | 0.804 | 0.804 |
| family | 0.15 | 0.776 | 0.8 |
| family | 0.2 | 0.745 | 0.796 |
| family | 0.25 | 0.71 | 0.792 |
| family | 0.5 | 0.509 | 0.772 |
| family | 0.75 | 0.305 | 0.751 |
| class | 0.0 | 0.75 | 0.727 |
| class | 0.05 | 0.721 | 0.723 |
| class | 0.1 | 0.689 | 0.719 |
| class | 0.15 | 0.656 | 0.714 |
| class | 0.2 | 0.621 | 0.71 |
| class | 0.25 | 0.585 | 0.706 |
| class | 0.5 | 0.4 | 0.684 |
| class | 0.75 | 0.239 | 0.661 |
| subclass | 0.0 | 0.748 | 0.723 |
| subclass | 0.05 | 0.718 | 0.719 |
| subclass | 0.1 | 0.687 | 0.715 |
| subclass | 0.15 | 0.654 | 0.71 |
| subclass | 0.2 | 0.619 | 0.706 |
| subclass | 0.25 | 0.583 | 0.702 |
| subclass | 0.5 | 0.397 | 0.679 |
| subclass | 0.75 | 0.237 | 0.656 |

### Reference × Method Performance

| key | ref_short | scvi | seurat |
| --- | --- | --- | --- |
| global | Cortical+Hipp. 10x | 0.927 | 0.926 |
| global | Cortical+Hipp. SSv4 | 0.892 | 0.846 |
| global | Motor cortex | 0.944 | 0.921 |
| global | Whole cortex | 0.944 | 0.893 |
| family | Cortical+Hipp. 10x | 0.863 | 0.829 |
| family | Cortical+Hipp. SSv4 | 0.799 | 0.768 |
| family | Motor cortex | 0.881 | 0.845 |
| family | Whole cortex | 0.875 | 0.816 |
| class | Cortical+Hipp. 10x | 0.766 | 0.729 |
| class | Cortical+Hipp. SSv4 | 0.683 | 0.669 |
| class | Motor cortex | 0.785 | 0.804 |
| class | Whole cortex | 0.785 | 0.726 |
| subclass | Cortical+Hipp. 10x | 0.763 | 0.731 |
| subclass | Cortical+Hipp. SSv4 | 0.687 | 0.66 |
| subclass | Motor cortex | 0.777 | 0.794 |
| subclass | Whole cortex | 0.781 | 0.724 |

### Reference Coverage Trade-off (intersection-restricted)

_Not applicable — old pipeline used NaN → 0 for cell types absent from a reference, so per-reference macro F1 EMMs are directly comparable across references; no intersection restriction needed._

### Reference Subsample Size

| key | subsample_ref | EMM |
| --- | --- | --- |
| global | 500 | 0.922 [0.843–0.963] |
| global | 100 | 0.919 [0.836–0.962] |
| global | 50 | 0.905 [0.811–0.955] |
| family | 500 | 0.848 [0.759–0.908] |
| family | 100 | 0.848 [0.759–0.908] |
| family | 50 | 0.834 [0.740–0.899] |
| class | 500 | 0.757 [0.609–0.861] |
| class | 100 | 0.753 [0.605–0.859] |
| class | 50 | 0.738 [0.586–0.849] |
| subclass | 500 | 0.754 [0.620–0.851] |
| subclass | 100 | 0.751 [0.617–0.850] |
| subclass | 50 | 0.737 [0.600–0.840] |

### Biological Covariates

**treatment_state**

| key | treatment_state | EMM |
| --- | --- | --- |
| global | no treatment | 0.924 [0.846–0.964] |
| global | treatment | 0.921 [0.839–0.963] |
| family | no treatment | 0.845 [0.754–0.906] |
| family | treatment | 0.852 [0.764–0.910] |
| class | no treatment | 0.759 [0.613–0.863] |
| class | treatment | 0.754 [0.606–0.859] |
| subclass | no treatment | 0.755 [0.623–0.853] |
| subclass | treatment | 0.752 [0.618–0.850] |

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

**subclass — hard / high-variance labels (mean F1 < 0.75 or std > 0.20):**

| key | label | n_studies | mean_f1 | std_f1 | mean_precision | mean_recall | failure_mode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subclass | OPC | 6 | 0.016 | 0.007 | 0.665 | 0.023 | — |
| subclass | Microglia | 6 | 0.116 | 0.037 | 0.964 | 0.11 | Label escape |
| subclass | Neural stem cell | 2 | 0.155 | 0.051 | 0.303 | 0.258 | Coverage failure |
| subclass | Macrophage | 2 | 0.203 | 0.08 | 0.137 | 0.726 | Over-prediction |
| subclass | Pericyte | 1 | 0.281 | nan | 1.0 | 0.259 | Label escape |
| subclass | CA1-ProS | 1 | 0.504 | nan | 0.962 | 0.433 | Label escape |
| subclass | Cajal-Retzius cell | 2 | 0.506 | 0.227 | 0.904 | 0.496 | Label escape; Study variance |
| subclass | CA3 | 1 | 0.542 | nan | 0.833 | 0.537 | — |
| subclass | DG | 1 | 0.647 | nan | 0.999 | 0.605 | — |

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
| global | seurat | 0.736 | 0.629 | 0.107 |
| family | seurat | 0.711 | 0.697 | 0.014 |
| class | seurat | 0.594 | 0.54 | 0.054 |
| subclass | seurat | 0.615 | 0.572 | 0.043 |
_Per-query macro F1 implicitly weights labels by their query abundance; mean of per-label means weights all labels equally. Disagreement on method ordering signals that one method dominates on abundant labels while another wins on rarer ones._

No method-ordering disagreements detected.

### Hippocampal Contamination

_Not available — old pipeline does not write `contamination.tsv`. Re-run on the new pipeline (knn branch) to obtain contamination estimates._

### Assay Exploration (mouse only)

| key | ref_type | query_type | EMM |
| --- | --- | --- | --- |
| global | cell_only | single-cell | 0.705 [0.698–0.712] |
| global | cell_and_nucleus | single-cell | 0.751 [0.745–0.757] |
| global | cell_only | single-nucleus | 0.894 [0.885–0.903] |
| global | cell_and_nucleus | single-nucleus | 0.890 [0.882–0.898] |
| family | cell_only | single-cell | 0.703 [0.698–0.708] |
| family | cell_and_nucleus | single-cell | 0.749 [0.744–0.753] |
| family | cell_only | single-nucleus | 0.811 [0.801–0.821] |
| family | cell_and_nucleus | single-nucleus | 0.842 [0.833–0.850] |
| class | cell_only | single-cell | 0.576 [0.570–0.582] |
| class | cell_and_nucleus | single-cell | 0.648 [0.643–0.654] |
| class | cell_only | single-nucleus | 0.676 [0.662–0.689] |
| class | cell_and_nucleus | single-nucleus | 0.697 [0.685–0.710] |
| subclass | cell_only | single-cell | 0.604 [0.598–0.609] |
| subclass | cell_and_nucleus | single-cell | 0.671 [0.666–0.676] |
| subclass | cell_only | single-nucleus | 0.661 [0.648–0.674] |
| subclass | cell_and_nucleus | single-nucleus | 0.663 [0.650–0.675] |

### F1 vs Compute Trade-off (per taxonomy level)

- **global**: 5 Pareto-optimal configs span F1 0.561–0.757 and 0.04–0.05 hours. Cheapest: **scVI / Cortical+Hipp. SSv4 / ss=100** (F1=0.561, 0.04 h). Best F1: **scVI / Motor cortex / ss=500** (F1=0.757, 0.05 h) — +0.196 F1 costs +0.00 h.
- **family**: 4 Pareto-optimal configs span F1 0.619–0.756 and 0.04–0.04 hours. Cheapest: **scVI / Cortical+Hipp. SSv4 / ss=100** (F1=0.619, 0.04 h). Best F1: **scVI / Whole cortex / ss=100** (F1=0.756, 0.04 h) — +0.137 F1 costs +0.00 h.
- **class**: 5 Pareto-optimal configs span F1 0.521–0.690 and 0.04–0.21 hours. Cheapest: **scVI / Motor cortex / ss=100** (F1=0.521, 0.04 h). Best F1: **Seurat / Whole cortex / ss=500** (F1=0.690, 0.21 h) — +0.169 F1 costs +0.17 h.
- **subclass**: 5 Pareto-optimal configs span F1 0.486–0.694 and 0.04–0.11 hours. Cheapest: **scVI / Motor cortex / ss=100** (F1=0.486, 0.04 h). Best F1: **Seurat / Whole cortex / ss=100** (F1=0.694, 0.11 h) — +0.208 F1 costs +0.07 h.

### Computational Time

| method | step | subsample_ref | mean_duration | mean_memory |
| --- | --- | --- | --- | --- |
| scVI | Query Processing | 50 | 0.025 | 0.019 |
| scVI | Query Processing | 100 | 0.025 | 0.019 |
| scVI | Query Processing | 500 | 0.025 | 0.019 |
| Seurat | Prediction | 50 | 0.018 | 0.019 |
| Seurat | Prediction | 100 | 0.019 | 0.018 |
| Seurat | Prediction | 500 | 0.045 | 0.022 |
| Seurat | Query Processing | 50 | 0.051 | 0.03 |
| Seurat | Query Processing | 100 | 0.051 | 0.03 |
| Seurat | Query Processing | 500 | 0.051 | 0.03 |
| Seurat | Ref Processing | 50 | 0.05 | 0.05 |
| Seurat | Ref Processing | 100 | 0.038 | 0.032 |
| Seurat | Ref Processing | 500 | 0.114 | 0.025 |
| scVI | Prediction | 50 | 0.018 | 0.013 |
| scVI | Prediction | 100 | 0.017 | 0.013 |
| scVI | Prediction | 500 | 0.022 | 0.013 |


---
