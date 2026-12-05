/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT MODULES
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

include { ADD_PARAMS             } from "$projectDir/modules/local/add_params/main"
include { AGGREGATE_RESULTS      } from "$projectDir/modules/local/aggregate_results/main"
include { PLOT_CUTOFF            } from "$projectDir/modules/local/plot_cutoff/main"
include { PLOT_COMPTIME          } from "$projectDir/modules/local/plot_comptime/main"
include { PLOT_F1_DISTRIBUTIONS  } from "$projectDir/modules/local/plot_f1_distributions/main"
include { MODEL_EVAL_AGGREGATED  } from "$projectDir/modules/local/model_eval_aggregated/main"
include { PLOT_PUB_FIGURES       } from "$projectDir/modules/local/plot_pub_figures/main"
include { JOIN_METADATA           } from "$projectDir/modules/local/join_metadata/main"
include { MODEL_ASSAY_EFFECTS     } from "$projectDir/modules/local/model_assay_effects/main"
include { PLOT_ASSAY_EXPLORATION  } from "$projectDir/modules/local/plot_assay_exploration/main"
include { STUDY_VARIANCE          } from "$projectDir/modules/local/study_variance/main"
include { PLOT_CELLTYPE_WINNERS   } from "$projectDir/modules/local/plot_celltype_winners/main"
include { PLOT_CONFIG_RANKING     } from "$projectDir/modules/local/plot_config_ranking/main"

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    RUN MAIN WORKFLOW
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow EVALUATION_SUMMARY {

    //
    // CHANNEL: Prepare input channel from results directory
    //
    Channel
        .fromPath("${params.results}/*/*", type: 'dir')
        // Old single pipeline: params.yaml in every cutoff dir. annotation-benchmark score/: one
        // score_params.yaml per ref_N; add_params.py takes the cutoff from the dir name.
        .filter { file("${it}/params.yaml").exists() || file("${it.getParent()}/score_params.yaml").exists() }
        .map { pipeline_run_dir ->
            def pipeline_run_dirname = pipeline_run_dir.getParent().getName().toString() + "_" + pipeline_run_dir.getName().toString()
            def params_file = file("${pipeline_run_dir}/params.yaml").exists() ? "${pipeline_run_dir}/params.yaml" : "${pipeline_run_dir.getParent()}/score_params.yaml"
            def ref_obs = "${pipeline_run_dir}/refs/"
            def pipeline_results = []
            pipeline_run_dir.eachDir { dir ->
                if (dir.getName() in ['scvi_rf', 'scvi_knn', 'seurat']) {
                    def dir_path = dir.toString()
                    pipeline_results << dir_path
                }
            }
            [pipeline_run_dirname, params_file, ref_obs, pipeline_results.flatten().join(' ')]
        }
        .set { ch_all_pipeline_results }

    //
    // MODULE: Add parameters to results files
    //
    ADD_PARAMS(ch_all_pipeline_results)

    //
    // MODULE: Aggregate results across runs
    //
    ch_f1_params_added = ADD_PARAMS.out.f1_results_params
        .flatten()
        .filter { f ->
            if (params.max_cutoff == null) return true
            def m = (f.name =~ /cutoff_([0-9.]+)_f1_results/)
            m ? (m[0][1] as double) <= (params.max_cutoff as double) : true
        }
        .toList()

    AGGREGATE_RESULTS(
        ch_f1_params_added,
        params.metadata_dir ?: "",
        params.remove_outliers ?: null
    )

    //
    // MODULE: Join study and reference metadata (mouse only)
    //
    if (params.organism == 'mus_musculus') {
        JOIN_METADATA(
            AGGREGATE_RESULTS.out.sample_results_aggregated,
            AGGREGATE_RESULTS.out.label_results_aggregated,
            file("${projectDir}/assets/study_metadata_mus_musculus.tsv"),
            file("${projectDir}/assets/reference_metadata_mus_musculus.tsv")
        )

        ch_sample_results = JOIN_METADATA.out.sample_results
        ch_label_results  = JOIN_METADATA.out.label_results

        //
        // MODULE: Model assay effects (mouse only)
        //
        MODEL_ASSAY_EFFECTS(ch_sample_results)

        //
        // MODULE: Plot assay exploration (mouse only)
        //
        PLOT_ASSAY_EXPLORATION(ch_sample_results, MODEL_ASSAY_EFFECTS.out.contrasts)

    } else {
        ch_sample_results = AGGREGATE_RESULTS.out.sample_results_aggregated
        ch_label_results  = AGGREGATE_RESULTS.out.label_results_aggregated
    }

    //
    // MODULE: Plot cutoff analysis
    //
    if (!params.skip_modeling) {
        PLOT_CUTOFF(ch_sample_results, ch_label_results)
    }

    //
    // MODULE: Plot F1 score distributions (macro and per-label)
    //
    PLOT_F1_DISTRIBUTIONS(ch_sample_results, ch_label_results)

    //
    // MODULE: Compute between-study variance per cell type
    //
    STUDY_VARIANCE(ch_label_results)

    //
    // MODULE: Per cell type F1 by classifier, best classifier marked
    //
    PLOT_CELLTYPE_WINNERS(ch_label_results)

    //
    // MODULE: Rank method x reference x cutoff configs by mean macro F1 across studies
    //
    PLOT_CONFIG_RANKING(ch_sample_results)

    //
    // MODULE: Plot computation time (walks trace files in parallel and plots in one Python step)
    //
    PLOT_COMPTIME("${params.results}")

    //
    // MODULE: Model evaluation for aggregated results (macro F1)
    //
    if (!params.skip_modeling) {
        MODEL_EVAL_AGGREGATED(ch_sample_results)

        // Combined files now contain all keys with a 'key' column
        ch_cutoff_effects      = MODEL_EVAL_AGGREGATED.out.cutoff_effects.ifEmpty(file('NO_FILE'))
        ch_reference_emmeans   = MODEL_EVAL_AGGREGATED.out.reference_method_emmeans
        ch_method_emmeans      = MODEL_EVAL_AGGREGATED.out.method_emmeans
        ch_all_emmeans_summary = MODEL_EVAL_AGGREGATED.out.all_emmeans_summary
        ch_model_coefs         = MODEL_EVAL_AGGREGATED.out.model_coefs

        //
        // MODULE: Generate publication figures
        //
        // Note: Combined files contain all keys - filtering by key happens in R script
        PLOT_PUB_FIGURES(
            ch_sample_results,
            ch_cutoff_effects,
            ch_reference_emmeans,
            ch_method_emmeans,
            ch_all_emmeans_summary,
            ch_model_coefs
        )
    }

}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    COMPLETION HANDLERS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow.onError = {
    println "Error: something went wrong, check the pipeline log at '.nextflow.log"
}

workflow.onComplete = {
    println "Pipeline completed successfully!"
    println "Results are available in: ${params.outdir}"
}
