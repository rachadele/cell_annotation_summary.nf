process AGGREGATE_RESULTS {
    input:
    path(f1_results_params, stageAs: "inputs/?/*")
    val  metadata_dir
    val  remove_outliers

    output:
    path "sample_results.tsv.gz",         emit: sample_results_aggregated
    path "label_results.tsv.gz" ,         emit: label_results_aggregated
    path "sample_results_summary.tsv.gz", emit: sample_results_summary
    path "**factor**tsv.gz"
    path "**summary.tsv.gz"
    path "contamination.tsv", optional: true

    script:
    def metadata_arg  = metadata_dir  ? "--metadata_dir ${metadata_dir}"           : ""
    def outliers_arg  = (remove_outliers && remove_outliers != 'null') ? "--remove_outliers ${remove_outliers.join(' ')}" : ""
    """
    python ${projectDir}/bin/aggregate_results.py --pipeline_results ${f1_results_params} ${metadata_arg} ${outliers_arg} --region_areas ${projectDir}/assets/region_areas_homo_sapiens.tsv
    """
}
