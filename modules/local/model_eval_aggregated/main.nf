process MODEL_EVAL_AGGREGATED {

    input:
    path aggregated_f1_results

    output:
    path "**/figures/**/*.png"            , emit: figures, optional: true
    path "**/files/*.tsv"                 , emit: all_results
    path "**/files/model_coefs.tsv"       , emit: model_coefs
    path "**/files/method_cutoff_effects.tsv", emit: cutoff_effects, optional: true
    path "**/files/reference_method_emmeans_summary.tsv", emit: reference_method_emmeans
    path "**/files/method_emmeans_summary.tsv", emit: method_emmeans
    path "**/files/*_emmeans_summary.tsv" , emit: all_emmeans_summary

    script:
    def subsample_arg = params.subsample_ref_emmeans ? "--subsample_ref_emmeans ${params.subsample_ref_emmeans}" : ""
    """
    # model v2: cutoff fit as a factor, glmmTMB iter.max 2000 (this comment also busts the -resume cache)
    Rscript ${projectDir}/bin/model_performance_aggregated.R \
        --aggregated_f1_results ${aggregated_f1_results} \
        --emmeans_cutoff ${params.emmeans_cutoff} \
        --plot_keys ${params.plot_keys} \
        ${subsample_arg}
    """
}
