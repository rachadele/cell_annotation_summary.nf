# Cell-Type Annotation Benchmarking: Raw Tables

Companion to `summary.md`. Full per-cell-type matrices, Pareto configs, reference coverage, pairwise contrasts.

---

# homo_sapiens_main_branch

## Pareto-Optimal Configurations (full table)

| key | method_display | reference | subsample_ref | mean_f1 | total_duration_hrs | total_memory_gb |
| --- | --- | --- | --- | --- | --- | --- |
| subclass | scVI | SEA-AD DLPFC | 500 | 0.868 | 0.04 | 0.02 |
| subclass | scVI | Whole cortex | 500 | 0.867 | 0.04 | 0.02 |
| subclass | scVI | SEA-AD DLPFC | 100 | 0.866 | 0.04 | 0.02 |
| subclass | scVI | Whole cortex | 50 | 0.86 | 0.039 | 0.02 |
| subclass | scVI | SEA-AD MTG | 50 | 0.856 | 0.039 | 0.02 |
| subclass | scVI | SEA-AD DLPFC | 50 | 0.854 | 0.039 | 0.02 |
| subclass | scVI | Dissection AnG | 50 | 0.849 | 0.039 | 0.02 |
| subclass | scVI | Dissection ACC | 50 | 0.847 | 0.039 | 0.02 |
| subclass | scVI | Dissection V1 | 50 | 0.843 | 0.039 | 0.02 |
| subclass | scVI | Dissection S1 | 50 | 0.839 | 0.039 | 0.02 |
| subclass | scVI | Dissection A1 | 50 | 0.836 | 0.039 | 0.02 |
| subclass | scVI | Dissection DFC | 50 | 0.762 | 0.039 | 0.02 |
| subclass | scVI | Human MC SMART-seq | 50 | 0.732 | 0.039 | 0.02 |
| class | scVI | SEA-AD DLPFC | 500 | 0.945 | 0.04 | 0.02 |
| class | scVI | SEA-AD MTG | 500 | 0.941 | 0.04 | 0.02 |
| class | scVI | SEA-AD MTG | 100 | 0.941 | 0.04 | 0.02 |
| class | scVI | SEA-AD DLPFC | 100 | 0.941 | 0.04 | 0.02 |
| class | scVI | SEA-AD MTG | 50 | 0.933 | 0.039 | 0.02 |
| class | scVI | Dissection S1 | 50 | 0.927 | 0.039 | 0.02 |
| class | scVI | Whole cortex | 50 | 0.927 | 0.039 | 0.02 |
| class | scVI | Dissection AnG | 50 | 0.924 | 0.039 | 0.02 |
| class | scVI | Dissection ACC | 50 | 0.922 | 0.039 | 0.02 |
| class | scVI | SEA-AD DLPFC | 50 | 0.921 | 0.039 | 0.02 |
| class | scVI | Dissection A1 | 50 | 0.917 | 0.039 | 0.02 |
| class | scVI | Dissection V1 | 50 | 0.907 | 0.039 | 0.02 |
| class | scVI | Dissection DFC | 50 | 0.881 | 0.039 | 0.02 |
| class | scVI | Human MC SMART-seq | 50 | 0.745 | 0.039 | 0.02 |
| family | scVI | SEA-AD DLPFC | 500 | 0.986 | 0.04 | 0.02 |
| family | scVI | Whole cortex | 500 | 0.985 | 0.04 | 0.02 |
| family | scVI | SEA-AD MTG | 500 | 0.985 | 0.04 | 0.02 |
| family | scVI | SEA-AD MTG | 100 | 0.984 | 0.04 | 0.02 |
| family | scVI | Whole cortex | 100 | 0.984 | 0.04 | 0.02 |
| family | scVI | Dissection S1 | 100 | 0.983 | 0.04 | 0.02 |
| family | scVI | SEA-AD DLPFC | 100 | 0.983 | 0.04 | 0.02 |
| family | scVI | Dissection A1 | 100 | 0.983 | 0.04 | 0.02 |
| family | scVI | Whole cortex | 50 | 0.982 | 0.039 | 0.02 |
| family | scVI | SEA-AD MTG | 50 | 0.981 | 0.039 | 0.02 |
| family | scVI | Dissection ACC | 50 | 0.98 | 0.039 | 0.02 |
| family | scVI | Dissection A1 | 50 | 0.98 | 0.039 | 0.02 |
| family | scVI | Dissection S1 | 50 | 0.978 | 0.039 | 0.02 |
| family | scVI | Dissection V1 | 50 | 0.977 | 0.039 | 0.02 |
| family | scVI | SEA-AD DLPFC | 50 | 0.975 | 0.039 | 0.02 |
| family | scVI | Dissection AnG | 50 | 0.975 | 0.039 | 0.02 |
| family | scVI | Dissection DFC | 50 | 0.932 | 0.039 | 0.02 |
| family | scVI | Human MC SMART-seq | 50 | 0.927 | 0.039 | 0.02 |
| global | scVI | Whole cortex | 500 | 0.992 | 0.04 | 0.02 |
| global | scVI | SEA-AD DLPFC | 500 | 0.992 | 0.04 | 0.02 |
| global | scVI | Whole cortex | 50 | 0.992 | 0.039 | 0.02 |
| global | scVI | SEA-AD MTG | 50 | 0.99 | 0.039 | 0.02 |
| global | scVI | Dissection A1 | 50 | 0.989 | 0.039 | 0.02 |
| global | scVI | SEA-AD DLPFC | 50 | 0.989 | 0.039 | 0.02 |
| global | scVI | Dissection S1 | 50 | 0.989 | 0.039 | 0.02 |
| global | scVI | Dissection ACC | 50 | 0.987 | 0.039 | 0.02 |
| global | scVI | Dissection AnG | 50 | 0.984 | 0.039 | 0.02 |
| global | scVI | Dissection V1 | 50 | 0.982 | 0.039 | 0.02 |
| global | scVI | Dissection DFC | 50 | 0.971 | 0.039 | 0.02 |
| global | scVI | Human MC SMART-seq | 50 | 0.953 | 0.039 | 0.02 |

## Reference Cell-Type Coverage

**global**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GABAergic | 700 | 700 | 616 | 700 | 700 | 700 | 500 | 700 | 700 | 700 |
| Glutamatergic | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| Non-neuron | 586 | 600 | 40 | 580 | 600 | 592 | 513 | 600 | 600 | 632 |

**family**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astrocyte | 100 | 100 | 10 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| GABAergic | 700 | 700 | 616 | 700 | 700 | 700 | 500 | 700 | 700 | 700 |
| Glutamatergic | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| Microglia | 100 | 100 | 8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| OPC | 100 | 100 | 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Oligodendrocyte | 100 | 100 | 13 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Vascular | 186 | 200 | 6 | 180 | 200 | 192 | 113 | 200 | 200 | 232 |

**class**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astrocyte | 100 | 100 | 10 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Chandelier | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 100 | 100 | 100 |
| L2/3-6 IT | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| LAMP5 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Microglia | 100 | 100 | 8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| OPC | 100 | 100 | 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Oligodendrocyte | 100 | 100 | 13 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| PAX6 | 100 | 100 | 66 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| PVALB | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| SNCG | 100 | 100 | 50 | 100 | 100 | 100 | 0 | 100 | 100 | 100 |
| SST | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| VIP | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Vascular | 186 | 200 | 6 | 180 | 200 | 192 | 113 | 200 | 200 | 232 |
| deep layer non-IT | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 | 400 |

**subclass**

| label | Dissection: Angular gyrus (AnG) | Dissection: Anterior cingulate cor… | Dissection: Dorsolateral prefronta… | Dissection: Primary auditory corte… | Dissection: Primary somatosensory … | Dissection: Primary visual cortex(… | Human MC SMART-seq | Whole Taxonomy - DLPFC: Seattle Al… | Whole Taxonomy - MTG: Seattle Alzh… | Whole cortex |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astrocyte | 100 | 100 | 10 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Chandelier | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 100 | 100 | 100 |
| Endothelial | 97 | 100 | 3 | 94 | 100 | 100 | 70 | 100 | 100 | 100 |
| L2/3-6 IT | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L5 ET | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L5/6 NP | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L6 CT | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| L6b | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| LAMP5 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Microglia | 100 | 100 | 8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| OPC | 100 | 100 | 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Oligodendrocyte | 100 | 100 | 13 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| PAX6 | 100 | 100 | 66 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| PVALB | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Pericyte | 0 | 0 | 0 | 0 | 0 | 0 | 32 | 0 | 0 | 32 |
| SNCG | 100 | 100 | 50 | 100 | 100 | 100 | 0 | 100 | 100 | 100 |
| SST | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| VIP | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| VLMC | 89 | 100 | 3 | 86 | 100 | 92 | 11 | 100 | 100 | 100 |


---
