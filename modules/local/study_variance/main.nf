process STUDY_VARIANCE {

    input:
    path label_results_aggregated

    output:
    path "study_variance/study_variance_summary.tsv"

    script:
    """
    python ${projectDir}/bin/study_variance.py \\
        --label_results ${label_results_aggregated} \\
        --outdir study_variance \\
        --cutoff ${params.study_variance_cutoff}
    """
}
