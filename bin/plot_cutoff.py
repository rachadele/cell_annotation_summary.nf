#!/user/bin/python3

from pathlib import Path
import os
import sys
import scanpy as sc
import numpy as np
import pandas as pd
import anndata as ad
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_utils import read_tsv_chunked
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import statsmodels as sm
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import random
random.seed(42)

# Function to parse command line arguments
def parse_arguments():
    parser = argparse.ArgumentParser(description="Download model file based on organism, census version, and tree file.")
    parser.add_argument('--sample_results', type=str, help="Aggregated weighted results", default = "/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2025-01-30/mus_musculus/100/dataset_id/SCT/gap_false/aggregated_results/sample_results.tsv")
    parser.add_argument('--vars', type=str, nargs = "+", help="Names of factor columns")
    parser.add_argument('--label_results', type=str, help="Label level f1 results", default = "/space/grp/rschwartz/rschwartz/evaluation_summary.nf/2025-01-30/mus_musculus/100/dataset_id/SCT/gap_false/aggregated_results/label_results.tsv")
    parser.add_argument('--color_mapping_file', type=str, help="Mapping file", default = "/space/grp/rschwartz/rschwartz/evaluation_summary.nf/meta/color_mapping.tsv")
    parser.add_argument('--mapping_file', type=str, help="Mapping file", default = "/space/grp/rschwartz/rschwartz/nextflow_eval_pipeline/meta/census_map_mouse_author.tsv")
    parser.add_argument('--ref_keys', type=str, nargs='+', default=["subclass","class","family","global"], help="levels of granularity to plot")
    # deal with jupyter kernel arguments
    if __name__ == "__main__":
        known_args, _ = parser.parse_known_args()
        return known_args

def make_stable_colors(color_mapping_df):
    
    all_subclasses = sorted(color_mapping_df["subclass"])
    # i need to hardcode a separate color palette based on the mmus mapping file
    # Generate unique colors for each subclass
    color_palette = sns.color_palette("husl", n_colors=len(all_subclasses))
    subclass_colors = dict(zip(all_subclasses, color_palette))
    return subclass_colors
    
    
def plot_line(df, x, y, hue, col, style, title, xlabel, ylabel, save_path):
    # set global fontsize
    plt.rcParams.update({'font.size': 14})  # Set default font size for all plot elements
    
    all_levels = df[hue].unique()
    
    colors = {subclass: color for subclass, color in zip(all_levels, sns.hls_palette(len(all_levels)))}

    # change figure size
    plt.figure(figsize=(22, 10))
    g = sns.relplot(
        data=df, x=x, y=y,
        col=col, hue=hue, style=style, palette=colors,
        kind="line", height=4, aspect=0.75, legend="full"  # Adjust figure size
    )
   # title = ""
    #title.replace("_", " ").title()  # Capitalize and substitute "_" with " " 
    g.figure.suptitle("", y=1, x = 0.5)  # Add title above plots
    g.set_axis_labels(xlabel, ylabel)  # Set axis labels

    g.set(xticks=[0,0.25,0.5,0.75])
    # set xtick fontsize
    # Rotate x-tick labels for better visibility
    for ax in g.axes.flat:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize =12)  # Rotate 45 degrees and align
    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    # make legend fontzie smaller
    plt.setp(g._legend.get_texts(), fontsize=12)  # Adjust legend font size
    
   # plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")


def plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, 
                           outdir="label_f1_plots", level="global", score_col="f1_score", subclass_col = "subclass"):
    os.makedirs(outdir, exist_ok=True)
    new_outdir = os.path.join(outdir, subclass_col)
    os.makedirs(new_outdir, exist_ok=True)
    plt.rcParams.update({'font.size': 20})

    all_subclasses = sorted(levels[subclass_col])
    # remove unknown
    all_subclasses = [subclass for subclass in all_subclasses]
    subclass_colors = make_stable_colors(color_mapping_df)

    celltypes = levels[level]
    celltypes = [ct for ct in celltypes if ct != "unknown"]
    methods = sorted(label_results["method"].unique())

    rows, cols = len(celltypes), len(methods)
    fig, axes = plt.subplots(rows, cols, 
                             figsize=(cols * 6, rows * 5), squeeze=False, sharex=True, sharey=True)

    for i, celltype in enumerate(celltypes):

        group_subclasses = mapping_df[mapping_df[level] == celltype][subclass_col].unique()
        subclasses_to_plot = [subclass for subclass in all_subclasses if subclass in group_subclasses]
        if len(subclasses_to_plot) == 0:
           subclasses_to_plot = [celltype]

        filtered_df = label_results[(label_results["label"].isin(subclasses_to_plot)) & (label_results["key"] == subclass_col)]
        if isinstance(filtered_df["label"].dtype, pd.CategoricalDtype):
            filtered_df = filtered_df.assign(label=filtered_df["label"].cat.remove_unused_categories())

        if filtered_df.empty:
            print(f"No data available for cell type '{celltype}' with subclasses {subclasses_to_plot}. Skipping this cell type.")
            # remove the row from the axes
            for j in range(cols):
                axes[i, j].remove()  # Remove the subplot for this cell type
            continue
        
        
        for j, method in enumerate(methods):
            ax = axes[i, j]
            method_df = filtered_df[filtered_df["method"] == method]
            
            sns.lineplot(data=method_df, x="cutoff", y=score_col, hue="label", 
                         marker="o", 
                         palette={label: subclass_colors[label] for label in subclasses_to_plot}, ax=ax)
            if i == 0:
                ax.set_title(method)

            # Add legend only for the first subplot in each row
            if j == len(methods) - 1:
                ax.legend(title="Label", bbox_to_anchor=(1, 0.5), loc="center left", fontsize=14)
            else:
                ax.legend_.remove()  # Remove legend from other subplots in the row
    for ax in axes.flat:
        ax.set_xticks([0, 0.25, 0.5, 0.75])
        ax.set_xticklabels([0, 0.25, 0.5, 0.75])
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    plt.suptitle(f"{score_col.replace('_', ' ').title()} vs. Cutoff Across Cell Types", y=1)
    fig.tight_layout(rect=[0, 0, 1, 1])  # Adjust layout to fit legends

    # Save single figure
    save_path = os.path.join(new_outdir, f"all_celltypes_{score_col}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()



def save_label_cutoff_summary(label_results, outdir="label_f1_plots"):
    os.makedirs(outdir, exist_ok=True)
    group_cols = ["label", "key", "method", "cutoff", "reference", "subsample_ref"]
    agg = (
        label_results
        .groupby(group_cols, observed=True)[["f1_score", "precision", "recall"]]
        .agg(["mean", "std", "count"])
    )
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.rename(columns={"f1_score_count": "n_queries"}).drop(columns=["precision_count", "recall_count"])
    agg = agg.reset_index()
    agg.to_csv(os.path.join(outdir, "label_cutoff_summary.tsv"), sep="\t", index=False)


def main():

    args = parse_arguments()
    # Pre-cast core columns at read time so the full label_results frame
    # does not have to materialize as object/float64 first. Skip
    # query_region/ref_region — the categories loop below relies on those
    # being object dtype to apply str.replace.
    NUMERIC_DTYPES = {
        c: "float32" for c in [
            "f1_score", "precision", "recall", "accuracy",
            "weighted_f1", "weighted_precision", "weighted_recall",
            "macro_f1", "macro_precision", "macro_recall",
            "micro_f1", "micro_precision", "micro_recall",
            "nmi", "ari", "overall_accuracy",
            "cutoff", "subsample_ref",
        ]
    }
    CATEGORICAL_DTYPES = {
        c: "category" for c in [
            "method", "key", "label", "reference", "reference_acronym",
            "ref_split", "region_match", "organism",
            "sex", "disease_state", "dev_stage",
            "treatment", "treatment_state", "genotype", "strain", "age",
        ]
    }
    READ_DTYPES = {**NUMERIC_DTYPES, **CATEGORICAL_DTYPES}

    sample_results = pd.read_csv(args.sample_results, sep="\t", dtype=READ_DTYPES)
    sample_results["study"] = sample_results["query"].str.split(" ").str[0]

    # label_results.tsv.gz is multi-GB on HS; usecols + dtype keeps a single
    # read within the 128GB memory cap, but chunk it too (see plot_utils.
    # read_tsv_chunked) for headroom against the three-classifier row count.
    # Only columns actually consumed by plot_score_by_celltype() and
    # save_label_cutoff_summary() are loaded.
    LABEL_COLS = [
        "query", "label", "key", "method",
        "cutoff", "reference", "subsample_ref",
        "f1_score", "precision", "recall",
    ]
    label_results = read_tsv_chunked(args.label_results,
                                      usecols=LABEL_COLS, dtype=READ_DTYPES)
    label_results["study"] = label_results["query"].str.split("_").str[0]
    color_mapping_df = pd.read_csv(args.color_mapping_file, sep="\t")
    mapping_df = pd.read_csv(args.mapping_file, sep="\t")
    organism = sample_results["organism"].unique()[0]
    ref_keys = args.ref_keys 
    print(f"Reference keys for plotting: {ref_keys}")
    
    if organism == "homo_sapiens":
        categoricals = ['study','reference','method','ref_split','region_match',"sex","disease_state","dev_stage"]
    
    if organism == "mus_musculus":
        categoricals = ['study','reference','method','region_match','strain',"sex","genotype","age","treatment"]

    # Convert factor columns to categorical (skip those trimmed out of
    # label_results via usecols above)
    for factor in categoricals:
        if factor in sample_results.columns:
            sample_results[factor] = sample_results[factor].astype('category')
        if factor in label_results.columns:
            label_results[factor] = label_results[factor].astype('category')

    for factor in ["cutoff", "subsample_ref"]:
        if factor in sample_results.columns:
            sample_results[factor] = sample_results[factor].astype('float32')
        if factor in label_results.columns:
            label_results[factor] = label_results[factor].astype('float32')
   
    if organism == "homo_sapiens":
        categories = ['reference', 'ref_split', 'study', 'region_match', 'disease_state', 
                    'dev_stage', 'sex', 'query_region', 'ref_region', 'subsample_ref']
    if organism == "mus_musculus":
       categories = ['reference', 'ref_split', 'study', 'region_match', 'treatment', 
                    'age', 'sex', 'query_region', 'ref_region', 'subsample_ref','genotype','strain'] 


#--------plot label vs cutoff-------------
  # Define the levels for each category
    subclasses = label_results[label_results["key"] == "subclass"]["label"].unique()
    classes = label_results[label_results["key"] == "class"]["label"].unique()
    families = label_results[label_results["key"] == "family"]["label"].unique()
    globalss = label_results[label_results["key"] == "global"]["label"].unique()

    levels = {
        "subclass": subclasses,
        "class": classes,
        "family": families,
        "global": globalss
    }
    
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="f1_score", subclass_col="subclass")
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="precision")
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="recall")
   
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="f1_score", subclass_col="class")
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="precision", subclass_col="class")
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="recall", subclass_col="class")
     
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="f1_score", subclass_col="family")
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="precision", subclass_col="family")
    plot_score_by_celltype(label_results, levels, color_mapping_df, mapping_df, outdir="label_f1_plots", level=ref_keys[-1], score_col="recall", subclass_col="family")

    save_label_cutoff_summary(label_results, outdir="label_f1_plots")

    #-----------------plot weighted f1 score-------------------
    parent = "weighted_f1_plots"
    os.makedirs(parent, exist_ok=True)
    for key_value in sample_results["key"].unique():
        
        outdir = os.path.join(parent, key_value)
        os.makedirs(outdir, exist_ok=True)
        weighted_subset = sample_results[sample_results["key"] == key_value]
        # Convert the relevant categories into a long format for faceting

        
        # replace acce "_" with " " for all category
        # capitalize all strings
        for category in categories:
            if weighted_subset[category].dtype == "object":
                weighted_subset[category] = weighted_subset[category].str.replace("_", " ")

        plot_line(weighted_subset, x="cutoff", y="weighted_f1", col="method", hue="reference", xlabel="Cutoff", style=None,
                  ylabel="F1 Score", title=f"{key_value}", save_path=os.path.join(outdir,f"{key_value}_weighted_f1_score_ref.png"))

        plot_line(weighted_subset, x="cutoff", y="weighted_f1", col="method", hue="study", style=None, xlabel="Cutoff",
                  ylabel="F1 Score", title=f"{key_value}", save_path=os.path.join(outdir,f"{key_value}_weighted_f1_score_query.png"))


                                              
if __name__ == "__main__":
    main()