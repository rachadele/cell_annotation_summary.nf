process CELLTYPE_METRICS {

    input:
    path label_results_aggregated

    output:
    path "celltype_metrics/celltype_metrics_summary.tsv", emit: summary
    path "celltype_metrics/celltype_metrics_per_sample.tsv.gz", emit: per_sample
    path "celltype_metrics/manifest_celltype_metrics.json"

    script:
    def mapping = params.mapping_file ? "--mapping_file ${params.mapping_file}" : ""
    """
    python ${projectDir}/bin/celltype_metrics_summary.py \\
        --label_results ${label_results_aggregated} \\
        --organism ${params.organism} \\
        ${mapping} \\
        --data_version "census ${params.census_version}; results ${params.results}" \\
        --outdir celltype_metrics
    """
}
