process PLOT_COMPTIME {
    storeDir "${params.outdir}/comptime_plots"

    input:
    path all_runs_dir

    output:
    path "comptime.png"
    path "comptime_summary.tsv", emit: comptime_summary
    path "traces_combined.tsv.gz", emit: traces

    script:
    """
    python ${projectDir}/bin/plot_comptime.py --all_runs ${all_runs_dir}
    """
}
