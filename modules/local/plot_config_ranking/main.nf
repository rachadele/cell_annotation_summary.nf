process PLOT_CONFIG_RANKING {

    input:
    path sample_results_aggregated

    output:
    path "config_ranking/**", emit: ranking

    script:
    """
    for KEY in ${params.config_ranking_keys}; do
        python ${projectDir}/bin/plot_config_ranking.py \\
            --sample_results ${sample_results_aggregated} \\
            --key \$KEY \\
            --subsample_ref ${params.subsample_ref_emmeans} \\
            --cutoffs ${params.config_ranking_cutoffs} \\
            --out_dir config_ranking/\${KEY}_all_cutoffs

        python ${projectDir}/bin/plot_config_ranking.py \\
            --sample_results ${sample_results_aggregated} \\
            --key \$KEY \\
            --subsample_ref ${params.subsample_ref_emmeans} \\
            --cutoffs ${params.emmeans_cutoff} \\
            --out_dir config_ranking/\${KEY}_cutoff_${params.emmeans_cutoff}
    done
    """
}
