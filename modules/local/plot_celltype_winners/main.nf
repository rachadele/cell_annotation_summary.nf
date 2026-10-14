process PLOT_CELLTYPE_WINNERS {

    input:
    path label_results_aggregated

    output:
    path "celltype_winners/*.png", emit: figures
    path "celltype_winners/*.tsv", emit: tables
    path "celltype_winners/*.md"

    script:
    def organism = params.organism == 'homo_sapiens' ? 'Human' : (params.organism == 'mus_musculus' ? 'Mouse' : '')
    """
    python ${projectDir}/bin/plot_celltype_winners.py \\
        --label_results ${label_results_aggregated} \\
        --cutoff ${params.emmeans_cutoff} \\
        --subsample_ref ${params.subsample_ref_emmeans} \\
        --organism "${organism}" \\
        --outdir celltype_winners
    """
}
