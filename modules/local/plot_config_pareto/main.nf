process PLOT_CONFIG_PARETO {

    input:
    path sample_results_summary
    path comptime_summary

    output:
    path "config_pareto/config_pareto.png"
    path "config_pareto/config_pareto_table.tsv", emit: pareto_table

    script:
    def cutoff = params.emmeans_cutoff != null ? params.emmeans_cutoff : 0.0
    """
    python ${projectDir}/bin/plot_config_pareto.py \\
        --sample_results_summary ${sample_results_summary} \\
        --comptime_summary ${comptime_summary} \\
        --cutoff ${cutoff} \\
        --outdir config_pareto
    """
}
