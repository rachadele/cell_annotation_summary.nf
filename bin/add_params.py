    
#!/user/bin/python3

from pathlib import Path
import os
import pandas as pd
import argparse
import yaml

# Function to parse command line arguments
def parse_arguments():
    parser = argparse.ArgumentParser(description="Download model file based on organism, census version, and tree file.")
    parser.add_argument('--f1_results', type=str, nargs = "+", help="Directories containing F1 results", default=["/cosmos/data/nextflow-eval-pipeline/results/census-map-fixes/2024-07-01/mus_musculus/100/dataset_id/SCT/gap_false/ref_50/cutoff_0/seurat"])                                              
    parser.add_argument('--params_file', type=str, help="Path to the params file", default = "/cosmos/data/nextflow-eval-pipeline/results/census-map-fixes/2024-07-01/mus_musculus/100/dataset_id/SCT/gap_false/ref_50/cutoff_0/params.yaml")
    parser.add_argument('--run_name', type=str, help="Name of the original file", default = "ref_50")
    parser.add_argument('--ref_obs', type=str, default="/cosmos/data/nextflow-eval-pipeline/results/census-map-fixes/2024-07-01/mus_musculus/100/dataset_id/SCT/gap_false/ref_50/cutoff_0/refs")
    # deal with jupyter kernel arguments
    if __name__ == "__main__":
        known_args, _ = parser.parse_known_args()
        return known_args
  
def combine_ref_obs(ref_obs):
    combined_obs = pd.DataFrame()
    for root, dirs, files in os.walk(ref_obs):
        for file in files:
            temp = pd.read_csv(os.path.join(root, file), sep='\t')
            ref_name = file.split(".obs.tsv")[0]
            temp["reference"] = ref_name
            temp = temp[["subclass","reference"]] 
            value_counts = temp.value_counts().reset_index()
            combined_obs = pd.concat([value_counts, combined_obs], ignore_index=True)
    return combined_obs
    

def score_params_to_run_params(score, f1_result_dir):
    """annotation-benchmark score/ writes one score_params.yaml per ref_N. Rebuild the old
    per-cutoff params: stage 1 params (predict_dir/params.yaml) plus score params, with the
    cutoff taken from the cutoff_<x> dir name."""
    with open(os.path.join(score["predict_dir"], "params.yaml")) as fh:
        predict = yaml.safe_load(fh)
    if "baseline" in predict and isinstance(predict["baseline"], dict):
        # merged predict dir (e.g. baseline + WMB): shared run settings live under "baseline"
        predict = predict["baseline"]
    cutoff_dir = os.path.basename(os.path.dirname(os.path.normpath(f1_result_dir)))
    if not cutoff_dir.startswith("cutoff_"):
        raise ValueError(f"cannot read cutoff from {f1_result_dir}")
    # keep the old per-cutoff columns only
    out = {k: v for k, v in predict.items() if k not in ("seed", "git_commit", "git_branch", "started")}
    out["use_gap"] = score["use_gap"]
    out["nmads"] = score["nmads"]
    out["cutoff"] = float(cutoff_dir[len("cutoff_"):])
    return out


def main():
    args = parse_arguments()
    params_file = args.params_file
    f1_results = args.f1_results
    f1_results_df = pd.DataFrame()
    run_name = args.run_name
    ref_obs = args.ref_obs
    

    
    # Process params_file
    # check if file exists
    if not os.path.exists(params_file):
        raise FileNotFoundError(f"File '{params_file}' not found.")

    with open(params_file, "r") as file:
        parameters_dict = yaml.safe_load(file)  # Parse the YAML file into a Python dictionary

    if os.path.basename(params_file) == "score_params.yaml":
        parameters_dict = score_params_to_run_params(parameters_dict, f1_results[0])


    keys_to_drop = ["ref_collections", "ref_keys", "outdir", 
                    "batch_keys", "relabel_r", "relabel_q", "tree_file","queries_adata"]

    # Use a loop to remove keys
    for key in keys_to_drop:
        parameters_dict.pop(key, None)
            
    # Process f1_results
    for result_path in f1_results:  # Assuming f1_results is a list of paths
        method = result_path.split("/")[-1]  # Extract the method from the path
        for root, dirs, files in os.walk(result_path):
            for file in files:
                if file.endswith("summary.scores.tsv") or file.endswith("summary.scores.tsv.gz"):
                    print(f"Processing file: {root}")
                    # Check for .tsv files
                    tempdf = pd.read_csv(os.path.join(root, file), sep="\t")  # Read the .tsv file
                    tempdf["method"] = method  # Add a method column
                    for key, value in parameters_dict.items():
                        tempdf[key] = value
                    f1_results_df = pd.concat([f1_results_df, tempdf], ignore_index=True)  # Append to the DataFrame
    
    
    f1_results_df.to_csv(f"{run_name}_f1_results.tsv.gz", sep="\t", index=False, compression="gzip")
    
if __name__ == "__main__":
    main()