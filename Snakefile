
configfile: "config.yaml"

# =========================
# Input configuration
# =========================

RAW_DATA = config["raw_data"]
PROCESSED_DATA = config["processed_data"]

GROUP_COLUMN = config["groups_column"]
PATIENT_ID_COLUMN = config["patient_id_column"]
DATASET = config["dataset"]

# =========================
# Output configuration
# =========================

OUTPUTS = config["outputs"]
LOGS = config["logs"]
SCRIPTS = config["scripts"]

ANALYSIS_ENV = None


rule all:
    input:
        OUTPUTS["deduplication_audit"],
        OUTPUTS["dataset_verification"],
        OUTPUTS["pca"]["scores"],
        OUTPUTS["pca"]["loadings"],
        OUTPUTS["pca"]["variance"],
        OUTPUTS["pca"]["config"],
        OUTPUTS["plsda"]["scores"],
        OUTPUTS["plsda"]["loadings"],
        OUTPUTS["plsda"]["vip"],
        OUTPUTS["plsda"]["config"],
        OUTPUTS["pairwise_plsda"],
        OUTPUTS["volcano_plots"],
        OUTPUTS["heatmaps"]["significant"],
        OUTPUTS["heatmaps"]["variable"],
        OUTPUTS["clinical_check"],
        OUTPUTS["pca"]["comparison"],
        OUTPUTS["pathway"],
        OUTPUTS["msea"]


rule create_analysis_dataset:
    input:
        raw=RAW_DATA,
        script=SCRIPTS["create_dataset"]
    output:
        dataset=PROCESSED_DATA,
        audit=OUTPUTS["deduplication_audit"]
    params:
        patient_id_column=PATIENT_ID_COLUMN,
        expected_samples=DATASET["expected_samples"]
    log:
        LOGS["create_dataset"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.raw:q} "
        "--output {output.dataset:q} "
        "--audit-output {output.audit:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--expected-samples {params.expected_samples} "
        "> {log} 2>&1"


rule verify_analysis_dataset:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["verify_dataset"]
    output:
        OUTPUTS["dataset_verification"]
    params:
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN,
        expected_samples=DATASET["expected_samples"],
        expected_unique_patients=DATASET["expected_unique_patients"],
        expected_metabolite_features=DATASET["expected_metabolite_features"]
    log:
        LOGS["verify_dataset"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output {output:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--expected-samples {params.expected_samples} "
        "--expected-unique-patients {params.expected_unique_patients} "
        "--expected-metabolite-features {params.expected_metabolite_features} "
        "> {log} 2>&1"


rule run_pca:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["pca"]
    output:
        scores=OUTPUTS["pca"]["scores"],
        loadings=OUTPUTS["pca"]["loadings"],
        variance=OUTPUTS["pca"]["variance"],
        config=OUTPUTS["pca"]["config"]
    params:
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN
    log:
        LOGS["pca"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--scores-output {output.scores:q} "
        "--loadings-output {output.loadings:q} "
        "--variance-output {output.variance:q} "
        "--config-output {output.config:q} "
        "> {log} 2>&1"


rule run_plsda:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["plsda"]
    output:
        scores=OUTPUTS["plsda"]["scores"],
        loadings=OUTPUTS["plsda"]["loadings"],
        vip=OUTPUTS["plsda"]["vip"],
        config=OUTPUTS["plsda"]["config"]
    params:
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN
    log:
        LOGS["plsda"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--scores-output {output.scores:q} "
        "--loadings-output {output.loadings:q} "
        "--vip-output {output.vip:q} "
        "--config-output {output.config:q} "
        "> {log} 2>&1"


rule run_pairwise_analysis:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["pairwise"]
    output:
        directory(OUTPUTS["pairwise_plsda"])
    params:
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN
    log:
        LOGS["pairwise"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {output:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "> {log} 2>&1"


rule generate_volcano_plots:
    input:
        c_vs_h=OUTPUTS["pairwise_plsda"] + "/C_vs_H/differential_results.csv",
        c_vs_p=OUTPUTS["pairwise_plsda"] + "/C_vs_P/differential_results.csv",
        h_vs_p=OUTPUTS["pairwise_plsda"] + "/H_vs_P/differential_results.csv",
        script=SCRIPTS["volcano"]
    output:
        directory(OUTPUTS["volcano_plots"])
    params:
        alpha=config["volcano"]["alpha"],
        fold_change_threshold=config["volcano"]["fold_change_threshold"]
    log:
        LOGS["volcano"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--c-vs-h {input.c_vs_h:q} "
        "--c-vs-p {input.c_vs_p:q} "
        "--h-vs-p {input.h_vs_p:q} "
        "--output-dir {output:q} "
        "--alpha {params.alpha} "
        "--fold-change-threshold {params.fold_change_threshold} "
        "> {log} 2>&1"


rule run_significant_heatmaps:
    input:
        dataset=PROCESSED_DATA,
        c_vs_h=OUTPUTS["pairwise_plsda"] + "/C_vs_H/integrated_results.csv",
        c_vs_p=OUTPUTS["pairwise_plsda"] + "/C_vs_P/integrated_results.csv",
        script=SCRIPTS["significant_heatmaps"]
    output:
        directory(OUTPUTS["heatmaps"]["significant"])
    params:
        pairwise_dir=OUTPUTS["pairwise_plsda"],
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN,
        vip_threshold=config["heatmaps"]["significant"]["vip_threshold"],
        fdr_threshold=config["heatmaps"]["significant"]["fdr_threshold"],
        transform=config["heatmaps"]["significant"]["transform"],
        scaling=config["heatmaps"]["significant"]["scaling"]
    log:
        LOGS["significant_heatmaps"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--pairwise-dir {params.pairwise_dir:q} "
        "--output-dir {output:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--vip-threshold {params.vip_threshold} "
        "--fdr-threshold {params.fdr_threshold} "
        "--transform {params.transform:q} "
        "--scaling {params.scaling:q} "
        "> {log} 2>&1"


rule run_variable_heatmaps:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["variable_heatmaps"]
    output:
        directory(OUTPUTS["heatmaps"]["variable"])
    params:
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN,
        top_n=",".join(
            str(value) for value in config["heatmaps"]["variable"]["top_n"]
        ),
        transform=config["heatmaps"]["variable"]["transform"],
        scaling=config["heatmaps"]["variable"]["scaling"]
    log:
        LOGS["variable_heatmaps"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {output:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--top-n {params.top_n:q} "
        "--transform {params.transform:q} "
        "--scaling {params.scaling:q} "
        "> {log} 2>&1"



rule run_pathway_visualization:
    input:
        enrichment=config["inputs"]["pathway_enrichment"],
        network=config["inputs"]["pathway_network"],
        script=SCRIPTS["pathway"]
    output:
        directory(OUTPUTS["pathway"])
    params:
        alpha=config["pathway"]["alpha"],
        top_n=config["pathway"]["top_n"],
        export_png="--export-png" if config["pathway"]["export_png"] else ""
    log:
        LOGS["pathway"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input-enrichment {input.enrichment:q} "
        "--input-network {input.network:q} "
        "--output-dir {output:q} "
        "--alpha {params.alpha} "
        "--top-n {params.top_n} "
        "{params.export_png} "
        "> {log} 2>&1"


rule run_msea_visualization:
    input:
        c_vs_h=config["inputs"]["msea_c_vs_h"],
        c_vs_p=config["inputs"]["msea_c_vs_p"],
        script=SCRIPTS["msea"]
    output:
        directory(OUTPUTS["msea"])
    params:
        alpha=config["msea"]["alpha"],
        top_n=config["msea"]["top_n"],
        export_png="--export-png" if config["msea"]["export_png"] else ""
    log:
        LOGS["msea"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input-ch {input.c_vs_h:q} "
        "--input-cp {input.c_vs_p:q} "
        "--output-dir {output:q} "
        "--alpha {params.alpha} "
        "--top-n {params.top_n} "
        "{params.export_png} "
        "> {log} 2>&1"


rule check_clinical_confounders:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["clinical"]
    output:
        OUTPUTS["clinical_check"]
    params:
        group_column=GROUP_COLUMN
    log:
        LOGS["clinical"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output {output:q} "
        "--group-column {params.group_column:q} "
        "> {log} 2>&1"


rule compare_pca_transformations:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["pca_comparison"]
    output:
        directory(OUTPUTS["pca"]["comparison"])
    params:
        group_column=GROUP_COLUMN,
        patient_id_column=PATIENT_ID_COLUMN
    log:
        LOGS["pca_comparison"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {output:q} "
        "--group-column {params.group_column:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "> {log} 2>&1"



# =========================
# Patient-aware PLS-DA validation
# =========================

rule run_plsda_validation:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["plsda_validation"]
    output:
        summary=OUTPUTS["plsda_validation"] + "/cross_validation_summary_all_models.csv",
        permutation=OUTPUTS["plsda_validation"] + "/primary_permutation_summary.csv",
        config=OUTPUTS["plsda_validation"] + "/plsda_validation_config.json",
        checkpoint_ch=OUTPUTS["plsda_validation"] + "/checkpoints/permutation_C_vs_H_1component.csv",
        checkpoint_cp=OUTPUTS["plsda_validation"] + "/checkpoints/permutation_C_vs_P_1component.csv",
        checkpoint_hp=OUTPUTS["plsda_validation"] + "/checkpoints/permutation_H_vs_P_1component.csv",
        checkpoint_multiclass=OUTPUTS["plsda_validation"] + "/checkpoints/permutation_C_H_P_1component.csv",
        complete=OUTPUTS["plsda_validation"] + "/validation_complete.txt"
    params:
        patient_id_column=PATIENT_ID_COLUMN,
        n_splits=config["validation"]["plsda"]["n_splits"],
        n_repeats=config["validation"]["plsda"]["n_repeats"],
        n_bootstrap=config["validation"]["plsda"]["n_bootstrap"],
        n_permutations=config["validation"]["plsda"]["n_permutations"],
        confidence_level=config["validation"]["plsda"]["confidence_level"],
        random_state=config["validation"]["plsda"]["random_state"],
        components=" ".join(
            str(value)
            for value in config["validation"]["plsda"]["component_settings"]
        ),
        primary_components=config["validation"]["plsda"]["primary_components"]
    log:
        LOGS["plsda_validation"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {OUTPUTS[plsda_validation]:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--n-splits {params.n_splits} "
        "--n-repeats {params.n_repeats} "
        "--n-bootstrap {params.n_bootstrap} "
        "--n-permutations {params.n_permutations} "
        "--confidence-level {params.confidence_level} "
        "--random-state {params.random_state} "
        "--components {params.components} "
        "--primary-components {params.primary_components} "
        "> {log} 2>&1"


rule plot_plsda_validation:
    input:
        complete=OUTPUTS["plsda_validation"] + "/validation_complete.txt",
        script=SCRIPTS["validation_figures"]
    output:
        directory(OUTPUTS["plsda_validation"] + "/figures")
    log:
        LOGS["validation_figures"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input-dir {OUTPUTS[plsda_validation]:q} "
        "--output-dir {output:q} "
        "> {log} 2>&1"


# =========================
# Association analysis
# =========================

rule run_association:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["association"]
    output:
        associations=OUTPUTS["association"] + "/logistic_associations.csv",
        summary=OUTPUTS["association"] + "/logistic_summary.csv",
        encodings=OUTPUTS["association"] + "/covariate_encodings.csv"
    params:
        output_dir=OUTPUTS["association"]
    log:
        LOGS["association"]
    conda:
        ANALYSIS_ENV
    shell:
        "python -m metabolomics.association "
        "--input {input.dataset:q} "
        "--output-dir {params.output_dir:q} "
        "> {log} 2>&1"


# =========================
# Machine-learning analysis
# =========================

rule run_machine_learning:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["machine_learning"]
    output:
        manifest=OUTPUTS["machine_learning"] + "/run_manifest.json"
    params:
        output_dir=OUTPUTS["machine_learning"]
    log:
        LOGS["machine_learning"]
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {params.output_dir:q} "
        "> {log} 2>&1"


# Separate smoke test; preserves the existing full ML analysis.
rule run_machine_learning_smoke:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["machine_learning"]
    output:
        manifest=OUTPUTS["machine_learning_smoke"] + "/run_manifest.json"
    params:
        output_dir=OUTPUTS["machine_learning_smoke"]
    log:
        "logs/run_machine_learning_smoke.log"
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {params.output_dir:q} "
        "--smoke-test "
        "> {log} 2>&1"


# Separate smoke test; preserves full PLS-DA validation results.
rule run_plsda_validation_smoke:
    input:
        dataset=PROCESSED_DATA,
        script=SCRIPTS["plsda_validation"]
    output:
        complete=OUTPUTS["plsda_validation_smoke"] + "/validation_complete.txt"
    params:
        patient_id_column=PATIENT_ID_COLUMN,
        output_dir=OUTPUTS["plsda_validation_smoke"]
    log:
        "logs/run_plsda_validation_smoke.log"
    conda:
        ANALYSIS_ENV
    shell:
        "python {input.script} "
        "--input {input.dataset:q} "
        "--output-dir {params.output_dir:q} "
        "--patient-id-column {params.patient_id_column:q} "
        "--n-splits 2 "
        "--n-repeats 1 "
        "--n-bootstrap 50 "
        "--n-permutations 2 "
        "--confidence-level 0.95 "
        "--random-state 42 "
        "--components 1 "
        "--primary-components 1 "
        "> {log} 2>&1"
