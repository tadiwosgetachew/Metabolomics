
"""Run the metabolomics machine-learning analysis platform.

Primary predictive framework:
    - SelectKBest + Random Forest
    - SelectKBest + RBF-SVM
    - SelectKBest + Elastic Net Logistic Regression
    - All features + Random Forest
    - All features + RBF-SVM
    - All features + Elastic Net Logistic Regression

Comparisons:
    - C_vs_H
    - C_vs_P

A separate biological-signature CV analysis is run for each comparison.

All analyses use patient-aware cross-validation. Predictive operating
thresholds are selected from a separate calibration subset of each
outer-training fold.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metabolomics.data import load_metabolomics_data

from metabolomics.machine_learning.datasets import (
    prepare_comparison_from_loaded_data,
)

from metabolomics.machine_learning.nested_cv import (
    run_nested_cross_validation,
)

from metabolomics.machine_learning.signature_cv import (
    run_signature_cross_validation,
)

from metabolomics.machine_learning.reporting import (
    export_cv_report,
    export_comparison_report,
)

from metabolomics.machine_learning.stability import (
    build_stability_table,
    print_top_stable_features,
    export_stability_report,
)

from metabolomics.machine_learning.correlation import (
    export_spearman_correlations,
)


# ---------------------------------------------------------------------
# Project paths and primary analysis configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "metabolomics_224_samples.xlsx"
)

OUTPUT_ROOT = ROOT / "results" / "machine_learning"

COMPARISONS = (
    "C_vs_H",
    "C_vs_P",
)

# The primary framework intentionally excludes RFE, combined RFE,
# and narrow-panel configurations.
SELECTIONS = (
    "select_k_best",
    "all_features",
)

MODELS = (
    "random_forest",
    "svm",
    "elastic_net",
)

SELECTION_DIRECTORIES = {
    "select_k_best": "nested_cv_select_k_best",
    "all_features": "nested_cv_all_features",
}

DEFAULT_TARGET_SENSITIVITY = 0.90


# ---------------------------------------------------------------------
# Logging and JSON utilities
# ---------------------------------------------------------------------

def configure_logging(output_dir: Path) -> logging.Logger:
    """Configure console and file logging."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = output_dir / "run_machine_learning.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                log_path,
                mode="a",
                encoding="utf-8",
            ),
        ],
        force=True,
    )

    return logging.getLogger(
        "metabolomics.machine_learning"
    )


def write_json(
    data: dict[str, Any],
    filepath: Path,
) -> None:
    """Write JSON while converting unsupported objects to strings."""

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with filepath.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Run patient-aware metabolomics machine-learning analyses."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_PATH,
        help="Processed input workbook.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
        help="Directory for machine-learning outputs.",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run a reduced cross-validation configuration to verify "
            "the complete workflow."
        ),
    )

    parser.add_argument(
        "--comparisons",
        nargs="+",
        choices=COMPARISONS,
        default=list(COMPARISONS),
        help="Comparisons to run. Default: both comparisons.",
    )

    parser.add_argument(
        "--selections",
        nargs="+",
        choices=SELECTIONS,
        default=list(SELECTIONS),
        help=(
            "Feature strategies to run. "
            "Default: select_k_best and all_features."
        ),
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
        help=(
            "Classifiers to run. Default: all three primary models."
        ),
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help=(
            "Number of parallel jobs for nested CV. "
            "Default: 1."
        ),
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed. Default: 42.",
    )

    parser.add_argument(
        "--target-sensitivity",
        type=float,
        default=DEFAULT_TARGET_SENSITIVITY,
        help=(
            "Target sensitivity used to select operating thresholds "
            "from calibration data. Must be greater than 0 and "
            "less than or equal to 1. Default: 0.90."
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------

def build_run_configuration(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Build and validate a record of the requested analysis."""

    if args.smoke_test:
        outer_splits = 2
        outer_repeats = 1
        inner_splits = 2
        signature_splits = 2
        signature_repeats = 1
        calibration_splits = 2
        run_type = "smoke_test"

    else:
        outer_splits = 5
        outer_repeats = 3
        inner_splits = 4
        signature_splits = 5
        signature_repeats = 3
        calibration_splits = 5
        run_type = "full"

    target_sensitivity = args.target_sensitivity

    if (
        not isinstance(target_sensitivity, (int, float))
        or isinstance(target_sensitivity, bool)
        or not 0 < target_sensitivity <= 1
    ):
        raise ValueError(
            "--target-sensitivity must be greater than 0 "
            "and less than or equal to 1."
        )

    predictive_analysis_count = (
        len(args.comparisons)
        * len(args.selections)
        * len(args.models)
    )

    signature_analysis_count = len(args.comparisons)

    return {
        "run_type": run_type,

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "data_path": str(DATA_PATH),
        "output_directory": str(OUTPUT_ROOT),

        "comparisons": list(args.comparisons),
        "nested_cv_selections": list(args.selections),
        "nested_cv_models": list(args.models),

        "planned_predictive_analyses": (
            predictive_analysis_count
        ),

        "planned_signature_analyses": (
            signature_analysis_count
        ),

        "planned_total_analyses": (
            predictive_analysis_count
            + signature_analysis_count
        ),

        "random_state": args.random_state,
        "n_jobs": args.n_jobs,

        "operating_threshold": {
            "target_sensitivity": float(target_sensitivity),
            "selection_method": (
                "Highest calibration threshold achieving "
                "the requested sensitivity"
            ),
            "calibration_split_fraction": 0.20,
            "calibration_split_strategy": (
                "Patient-aware split of each outer-training fold"
            ),
            "model_refitted_after_calibration": False,
            "score_types": {
                "random_forest": "probability",
                "svm": "decision_function",
                "elastic_net": "probability",
            },
        },

        "nested_cv": {
            "outer_splits": outer_splits,
            "outer_repeats": outer_repeats,
            "inner_splits": inner_splits,
            "calibration_splits": calibration_splits,
        },

        "biological_signature_cv": {
            "splits": signature_splits,
            "repeats": signature_repeats,
            "vip_threshold": 1.0,
            "fdr_alpha": 0.05,
        },

        "validation_notes": [
            "All cross-validation splitting is patient-aware.",
            (
                "Nested CV performs model selection within "
                "inner folds."
            ),
            (
                "The same random-state and dataset are used "
                "across predictive configurations to make "
                "outer split assignments reproducible."
            ),
            (
                "Operating thresholds are selected using a "
                "patient-independent calibration subset from "
                "each outer-training fold."
            ),
            (
                "Calibration observations are excluded from "
                "model fitting and hyperparameter tuning."
            ),
            (
                "The calibrated model is not refitted after "
                "threshold selection."
            ),
            (
                "The outer-test partition is not used to select "
                "the operating threshold."
            ),
            (
                "The requested sensitivity is a calibration "
                "target, not a guaranteed outer-test sensitivity."
            ),
            (
                "Calibration sample sizes and selected thresholds "
                "are recorded per outer fold."
            ),
            (
                "Biological signature CV selects VIP/FDR "
                "features within each outer training fold."
            ),
            (
                "Biological signature CV is a separate "
                "exploratory analysis, not one of the six "
                "primary predictive configurations."
            ),
            (
                "All-features analyses do not produce "
                "feature-selection stability claims."
            ),
            (
                "These analyses are internal validation, "
                "not external clinical validation."
            ),
        ],
    }


# ---------------------------------------------------------------------
# Analysis metadata
# ---------------------------------------------------------------------

def build_analysis_metadata(
    dataset: Any,
    configuration: dict[str, Any],
    analysis_name: str,
) -> dict[str, Any]:
    """Build metadata accompanying an exported analysis report."""

    class_counts = {
        str(label): int(count)
        for label, count in dataset.class_counts.items()
    }

    return {
        "analysis": analysis_name,
        "comparison": dataset.comparison,

        "positive_group": dataset.positive_group,
        "negative_group": dataset.negative_group,

        "n_samples": int(dataset.n_samples),
        "n_patients": int(dataset.n_patients),
        "n_features": int(dataset.n_features),

        "class_counts": class_counts,

        "random_state": configuration["random_state"],
        "run_type": configuration["run_type"],

        "operating_threshold": configuration[
            "operating_threshold"
        ],

        "validation_type": (
            "Internal patient-aware cross-validation "
            "with calibration-derived operating thresholds"
        ),

        "scientific_notes": [
            (
                "Feature selection and preprocessing are "
                "performed within model-training folds."
            ),
            (
                "Hyperparameter tuning excludes the separate "
                "operating-threshold calibration subset."
            ),
            (
                "Operating thresholds are selected using "
                "calibration labels only."
            ),
            (
                "The fitted model is applied unchanged to "
                "the outer-test partition."
            ),
            (
                "Outer test partitions are not used for "
                "model or threshold selection."
            ),
            (
                "The requested sensitivity is a calibration "
                "target and is not guaranteed on outer-test data."
            ),
            (
                "Repeated cross-validation predictions and "
                "folds are not independent observations."
            ),
            "No external validation cohort is available.",
        ],
    }


# ---------------------------------------------------------------------
# Nested cross-validation
# ---------------------------------------------------------------------

def run_nested_analysis(
    dataset: Any,
    comparison: str,
    selection: str,
    configuration: dict[str, Any],
    logger: logging.Logger,
    model: str = "random_forest",
) -> Any:
    """Run and export one nested-CV predictive configuration."""

    if selection not in SELECTION_DIRECTORIES:
        raise ValueError(
            f"Unsupported primary selection strategy: {selection}"
        )

    if model not in MODELS:
        raise ValueError(
            f"Unsupported primary model: {model}"
        )

    cv_config = configuration["nested_cv"]
    threshold_config = configuration["operating_threshold"]

    target_sensitivity = threshold_config[
        "target_sensitivity"
    ]

    suffix = (
        ""
        if model == "random_forest"
        else f"_{model}"
    )

    analysis_name = (
        f"{comparison}_nested_cv_{selection}{suffix}"
    )

    logger.info("=" * 72)
    logger.info("Starting %s", analysis_name)

    logger.info(
        "Model: %s | Selection: %s",
        model,
        selection,
    )

    logger.info(
        "Target sensitivity: %.3f",
        target_sensitivity,
    )

    logger.info(
        "Samples: %s | Patients: %s | Features: %s",
        dataset.n_samples,
        dataset.n_patients,
        dataset.n_features,
    )

    result = run_nested_cross_validation(
        dataset=dataset,
        selection=selection,

        n_outer_splits=cv_config["outer_splits"],
        n_outer_repeats=cv_config["outer_repeats"],
        n_inner_splits=cv_config["inner_splits"],
        n_calibration_splits=cv_config["calibration_splits"],

        random_state=configuration["random_state"],
        n_jobs=configuration["n_jobs"],

        model=model,

        target_sensitivity=target_sensitivity,

    )

    output_dir = (
        OUTPUT_ROOT
        / comparison
        / (
            SELECTION_DIRECTORIES[selection]
            + suffix
        )
    )

    metadata = build_analysis_metadata(
        dataset=dataset,
        configuration=configuration,
        analysis_name=analysis_name,
    )

    exported_files = export_cv_report(
        result=result,
        output_dir=output_dir,
        prefix=analysis_name,
        metadata=metadata,
    )

    # -------------------------------------------------------------
    # Feature-selection stability
    # -------------------------------------------------------------

    if selection == "select_k_best":

        stability = build_stability_table(result)

        logger.info(
            "Top 12 stable metabolites for %s:",
            analysis_name,
        )

        print_top_stable_features(
            stability,
            top_n=12,
        )

        stability_files = export_stability_report(
            result=result,
            output_dir=output_dir,
            prefix=analysis_name,
            top_n=30,
        )

        logger.info(
            "Feature-stability files: %s",
            stability_files,
        )

        # ---------------------------------------------------------
        # Spearman correlation of selected/stable metabolites
        # ---------------------------------------------------------

        correlation_files = export_spearman_correlations(
            dataset=dataset,
            feature_frequency=result.feature_frequency,
            output_dir=output_dir,
            prefix=analysis_name,
            top_n=12,
            min_frequency=0.0,
        )

        logger.info(
            "Spearman correlation files: %s",
            correlation_files,
        )

    else:
        logger.info(
            "Skipping feature-selection stability and stable-feature "
            "correlation reports: all_features includes every "
            "input feature and does not perform feature selection."
        )

    logger.info(
        "Outer-fold operating thresholds for %s: %s",
        analysis_name,
        result.fold_metrics[
            [
                "fold",
                "decision_threshold",
                "calibration_sensitivity",
                "calibration_specificity",
                "sensitivity",
                "specificity",
            ]
        ].to_dict(orient="records"),
    )

    logger.info(
        "Completed %s",
        analysis_name,
    )

    logger.info(
        "Exported report files: %s",
        exported_files,
    )

    return result


# ---------------------------------------------------------------------
# Biological signature cross-validation
# ---------------------------------------------------------------------

def run_biological_signature_analysis(
    dataset: Any,
    comparison: str,
    configuration: dict[str, Any],
    logger: logging.Logger,
) -> Any:
    """Run VIP + BH-FDR biological signature cross-validation."""

    cv_config = configuration["biological_signature_cv"]

    analysis_name = (
        f"{comparison}_biological_signature_cv"
    )

    logger.info("=" * 72)
    logger.info(
        "Starting %s",
        analysis_name,
    )

    result = run_signature_cross_validation(
        dataset=dataset,

        n_splits=cv_config["splits"],
        n_repeats=cv_config["repeats"],

        random_state=configuration["random_state"],

        vip_threshold=cv_config["vip_threshold"],
        alpha=cv_config["fdr_alpha"],
    )

    output_dir = (
        OUTPUT_ROOT
        / comparison
        / "biological_signature_cv"
    )

    metadata = build_analysis_metadata(
        dataset=dataset,
        configuration=configuration,
        analysis_name=analysis_name,
    )

    exported_files = export_cv_report(
        result=result,
        output_dir=output_dir,
        prefix=analysis_name,
        metadata=metadata,
    )

    logger.info(
        "Completed %s",
        analysis_name,
    )

    logger.info(
        "Exported report files: %s",
        exported_files,
    )

    return result


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------

def main() -> int:
    """Execute the complete machine-learning workflow."""

    global DATA_PATH, OUTPUT_ROOT

    args = parse_arguments()

    DATA_PATH = args.input.resolve()
    OUTPUT_ROOT = args.output_dir.resolve()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.n_jobs < 1:
        raise ValueError(
            "--n-jobs must be at least 1."
        )

    if args.random_state < 0:
        raise ValueError(
            "--random-state must be non-negative."
        )

    if not 0 < args.target_sensitivity <= 1:
        raise ValueError(
            "--target-sensitivity must be greater than 0 "
            "and less than or equal to 1."
        )

    logger = configure_logging(OUTPUT_ROOT)

    configuration = build_run_configuration(args)

    write_json(
        configuration,
        OUTPUT_ROOT / "run_configuration.json",
    )

    run_manifest: dict[str, Any] = {
        "configuration": configuration,
        "status": "running",
        "started_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "completed_analyses": [],
        "failed_analysis": None,
    }

    results: dict[str, Any] = {}

    try:
        logger.info("=" * 72)
        logger.info(
            "METABOLOMICS MACHINE-LEARNING WORKFLOW"
        )

        logger.info(
            "Run type: %s",
            configuration["run_type"],
        )

        logger.info(
            "Comparisons: %s",
            args.comparisons,
        )

        logger.info(
            "Feature strategies: %s",
            args.selections,
        )

        logger.info(
            "Models: %s",
            args.models,
        )

        logger.info(
            "Target sensitivity: %.3f",
            args.target_sensitivity,
        )

        logger.info(
            "Data file: %s",
            DATA_PATH,
        )

        logger.info(
            "Output directory: %s",
            OUTPUT_ROOT,
        )

        logger.info(
            "Planned analyses: %s",
            configuration["planned_total_analyses"],
        )

        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Processed dataset not found: {DATA_PATH}"
            )

        # ---------------------------------------------------------
        # Load the processed dataset once.
        # ---------------------------------------------------------

        logger.info(
            "Loading processed metabolomics dataset."
        )

        loaded_data = load_metabolomics_data(
            DATA_PATH
        )

        logger.info(
            "Loaded dataset: %s samples x %s metabolites",
            loaded_data["X"].shape[0],
            loaded_data["X"].shape[1],
        )

        # ---------------------------------------------------------
        # Run each requested comparison.
        # ---------------------------------------------------------

        for comparison in args.comparisons:

            logger.info("=" * 72)

            logger.info(
                "Preparing comparison: %s",
                comparison,
            )

            dataset = prepare_comparison_from_loaded_data(
                loaded_data,
                comparison,
            )

            logger.info(
                (
                    "%s | samples=%s | patients=%s | "
                    "features=%s | class_counts=%s"
                ),
                comparison,
                dataset.n_samples,
                dataset.n_patients,
                dataset.n_features,
                dataset.class_counts,
            )

            # -----------------------------------------------------
            # Six primary predictive configurations by default.
            # -----------------------------------------------------

            for selection in args.selections:

                for model in args.models:

                    analysis_name = (
                        f"{comparison}_nested_cv_"
                        f"{selection}"
                    )

                    if model != "random_forest":
                        analysis_name += f"_{model}"

                    run_manifest["current_analysis"] = (
                        analysis_name
                    )

                    result = run_nested_analysis(
                        dataset=dataset,
                        comparison=comparison,
                        selection=selection,
                        configuration=configuration,
                        logger=logger,
                        model=model,
                    )

                    results[analysis_name] = result

                    run_manifest[
                        "completed_analyses"
                    ].append(analysis_name)

                    write_json(
                        run_manifest,
                        OUTPUT_ROOT / "run_manifest.json",
                    )

            # -----------------------------------------------------
            # Separate biological-signature CV analysis.
            # -----------------------------------------------------

            analysis_name = (
                f"{comparison}_biological_signature_cv"
            )

            run_manifest["current_analysis"] = (
                analysis_name
            )

            result = run_biological_signature_analysis(
                dataset=dataset,
                comparison=comparison,
                configuration=configuration,
                logger=logger,
            )

            results[analysis_name] = result

            run_manifest[
                "completed_analyses"
            ].append(analysis_name)

            write_json(
                run_manifest,
                OUTPUT_ROOT / "run_manifest.json",
            )

        # ---------------------------------------------------------
        # Export combined performance comparison.
        # ---------------------------------------------------------

        if results:

            logger.info("=" * 72)

            logger.info(
                "Exporting combined performance comparison."
            )

            comparison_output_dir = (
                OUTPUT_ROOT / "comparison"
            )

            comparison_files = export_comparison_report(
                results=results,
                output_dir=comparison_output_dir,
                prefix="all_model_comparisons",
            )

            logger.info(
                "Combined comparison files: %s",
                comparison_files,
            )

        run_manifest["status"] = "completed"

        run_manifest.pop(
            "current_analysis",
            None,
        )

        logger.info("=" * 72)

        logger.info(
            "ALL REQUESTED ANALYSES COMPLETED SUCCESSFULLY."
        )

        logger.info(
            "Completed analyses: %s",
            len(run_manifest["completed_analyses"]),
        )

        return_code = 0

    except Exception as error:

        run_manifest["status"] = "failed"

        run_manifest["failed_analysis"] = (
            run_manifest.get("current_analysis")
        )

        run_manifest["error"] = str(error)

        logger.exception(
            "Machine-learning workflow failed: %s",
            error,
        )

        return_code = 1

    finally:

        run_manifest["finished_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        run_manifest[
            "number_of_completed_analyses"
        ] = len(
            run_manifest["completed_analyses"]
        )

        write_json(
            run_manifest,
            OUTPUT_ROOT / "run_manifest.json",
        )

        logger.info(
            "Run manifest saved to %s",
            OUTPUT_ROOT / "run_manifest.json",
        )

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
