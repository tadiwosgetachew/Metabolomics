
"""Run comprehensive leakage-safe PLS-DA validation.

Primary analysis:
    - Three pairwise binary models and one multiclass model.
    - One PLS component.
    - Repeated stratified cross-validation.
    - Bootstrap confidence intervals.
    - Permutation testing with resumable checkpoints.
    - Holm correction across four model-level permutation tests.

Sensitivity analysis:
    - Two PLS components.
    - Repeated stratified cross-validation.
    - Bootstrap confidence intervals.
    - No additional permutation testing.
"""

from pathlib import Path
import argparse
import json

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score

from metabolomics.data import (
    PATIENT_ID_COLUMN,
    load_metabolomics_data,
)
from metabolomics.validation.plsda_validation import validate_plsda
from metabolomics.validation.plsda_multiclass import (
    validate_plsda_multiclass,
)
from metabolomics.validation.confidence_intervals import (
    bootstrap_binary_metrics,
    bootstrap_multiclass_metrics,
)
from metabolomics.validation.permutation import run_permutation_test


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
OUTPUT_DIR = ROOT / "results" / "plsda_validation_patient_aware"

COMPARISONS = (
    ("C", "H"),
    ("C", "P"),
    ("H", "P"),
)

# One component is the prespecified primary analysis.
# Two components are a sensitivity analysis.
COMPONENT_SETTINGS = (1, 2)
PRIMARY_COMPONENTS = 1

N_SPLITS = 5
N_REPEATS = 10
N_BOOTSTRAP = 2000
N_PERMUTATIONS = 1000

CONFIDENCE_LEVEL = 0.95
RANDOM_STATE = 42


def holm_adjust(pvalues):
    """Return Holm-adjusted p-values, preserving the input index."""

    pvalues = pd.Series(pvalues, dtype=float)

    if pvalues.isna().any():
        raise ValueError("P-values must not contain missing values.")

    if ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError("P-values must be between 0 and 1.")

    number_of_tests = len(pvalues)

    if number_of_tests == 0:
        return pvalues.copy()

    ordered = pvalues.sort_values()
    adjusted_ordered = (
        ordered * [
            number_of_tests - rank
            for rank in range(number_of_tests)
        ]
    )

    adjusted_ordered = adjusted_ordered.cummax().clip(upper=1.0)

    adjusted = pd.Series(index=pvalues.index, dtype=float)
    adjusted.loc[ordered.index] = adjusted_ordered.values

    return adjusted


def save_confusion_matrix(matrix, title, output_path):
    """Save a confusion matrix as an interactive HTML heatmap."""

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix.values,
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            text=matrix.values,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Predicted group",
        yaxis_title="Actual group",
        template="plotly_white",
    )

    fig.write_html(output_path, include_plotlyjs=True)


def save_binary_roc(result, output_dir):
    """Save the aggregated out-of-fold binary ROC curve."""

    y_true = (
        result.predictions["true_label"] == result.positive_class
    ).astype(int)

    auc = roc_auc_score(y_true, result.predictions["score"])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=result.roc_curve["false_positive_rate"],
            y=result.roc_curve["true_positive_rate"],
            mode="lines",
            name=f"PLS-DA (AUC = {auc:.3f})",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash"),
            name="Chance",
        )
    )

    fig.update_layout(
        title=f"Cross-validated ROC: {result.comparison}",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
    )

    fig.write_html(
        output_dir / "roc_curve.html",
        include_plotlyjs=True,
    )


def save_multiclass_roc(result, output_dir):
    """Save one-vs-rest ROC curves for the multiclass model."""

    fig = go.Figure()

    for class_label, curve in result.roc_curves.items():
        fig.add_trace(
            go.Scatter(
                x=curve["false_positive_rate"],
                y=curve["true_positive_rate"],
                mode="lines",
                name=str(class_label),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash"),
            name="Chance",
        )
    )

    fig.update_layout(
        title="Multiclass PLS-DA: One-vs-Rest ROC Curves",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        template="plotly_white",
    )

    fig.write_html(
        output_dir / "roc_curves.html",
        include_plotlyjs=True,
    )


def save_binary_outputs(result, output_dir):
    """Save binary validation outputs."""

    result.fold_metrics.to_csv(
        output_dir / "cross_validation_metrics.csv",
        index=False,
    )

    result.summary_metrics.to_csv(
        output_dir / "cross_validation_summary.csv",
        index=False,
    )

    result.predictions.to_csv(
        output_dir / "out_of_fold_predictions.csv",
        index=False,
    )

    result.roc_curve.to_csv(
        output_dir / "roc_curve_data.csv",
        index=False,
    )

    result.confusion_matrix.to_csv(
        output_dir / "confusion_matrix.csv",
    )

    vip_output = result.vip_stability.copy()

    if "metabolite" not in vip_output.columns:
        vip_output = (
            vip_output
            .rename_axis("metabolite")
            .reset_index()
        )

    vip_output.to_csv(
        output_dir / "vip_stability.csv",
        index=False,
    )

    save_binary_roc(result, output_dir)

    save_confusion_matrix(
        result.confusion_matrix,
        f"Cross-validated Confusion Matrix: {result.comparison}",
        output_dir / "confusion_matrix.html",
    )

def save_multiclass_outputs(result, output_dir):
    """Save multiclass validation outputs."""

    result.fold_metrics.to_csv(
        output_dir / "cross_validation_metrics.csv",
        index=False,
    )

    result.summary_metrics.to_csv(
        output_dir / "cross_validation_summary.csv",
        index=False,
    )

    result.predictions.to_csv(
        output_dir / "out_of_fold_predictions.csv",
        index=False,
    )

    result.confusion_matrix.to_csv(
        output_dir / "confusion_matrix.csv",
    )

    vip_output = (
        result.vip_stability
        .rename_axis("metabolite")
        .reset_index()
    )

    vip_output.to_csv(
        output_dir / "vip_stability.csv",
        index=False,
    )

    for class_label, curve in result.roc_curves.items():
        curve.to_csv(
            output_dir / f"roc_curve_{class_label}.csv",
            index=False,
        )

    save_multiclass_roc(result, output_dir)

    save_confusion_matrix(
        result.confusion_matrix,
        "Multiclass PLS-DA Confusion Matrix",
        output_dir / "confusion_matrix.html",
    )


def run_binary_validation(
    X, groups, patient_ids, comparison, n_components, output_dir
):
    """Run binary cross-validation and bootstrap confidence intervals."""

    result = validate_plsda(
        X=X,
        groups=groups,
        n_components=n_components,
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        n_permutations=0,
        random_state=RANDOM_STATE,
        patient_ids=patient_ids,
    )

    save_binary_outputs(result, output_dir)

    y_true = result.predictions["true_label"]
    y_score = result.predictions["score"]

    bootstrap = bootstrap_binary_metrics(
        y_true=y_true,
        y_score=y_score,
        positive_label=result.positive_class,
        n_bootstrap=N_BOOTSTRAP,
        confidence_level=CONFIDENCE_LEVEL,
        threshold=0.0,
        random_state=RANDOM_STATE,
    )

    bootstrap.to_csv(
        output_dir / "bootstrap_confidence_intervals.csv",
        index=False,
    )

    auc = roc_auc_score(
        (y_true == result.positive_class).astype(int),
        y_score,
    )

    summary = {
        "model": comparison,
        "model_type": "binary",
        "components": n_components,
        "samples": len(X),
        "balanced_accuracy_mean": result.fold_metrics[
            "balanced_accuracy"
        ].mean(),
        "balanced_accuracy_sd": result.fold_metrics[
            "balanced_accuracy"
        ].std(),
        "roc_auc_mean_fold": result.fold_metrics["roc_auc"].mean(),
        "roc_auc_oof": auc,
    }

    print("\nCross-validation summary:")
    print(result.summary_metrics.to_string(index=False))

    print(f"Aggregated out-of-fold ROC-AUC: {auc:.4f}")
    print("\nBootstrap confidence intervals:")
    print(bootstrap.to_string(index=False))

    return summary


def run_multiclass_validation(
    X, groups, patient_ids, n_components, output_dir
):
    """Run multiclass cross-validation and bootstrap confidence intervals."""

    result = validate_plsda_multiclass(
        X=X,
        groups=groups,
        n_components=n_components,
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        patient_ids=patient_ids,
    )

    save_multiclass_outputs(result, output_dir)

    score_columns = {
        class_label: f"response_{class_label}"
        for class_label in result.classes
    }

    y_scores = result.predictions[
        list(score_columns.values())
    ].copy()

    y_scores.columns = list(score_columns.keys())

    bootstrap = bootstrap_multiclass_metrics(
        y_true=result.predictions["true_class"],
        y_scores=y_scores,
        n_bootstrap=N_BOOTSTRAP,
        confidence_level=CONFIDENCE_LEVEL,
        random_state=RANDOM_STATE,
    )

    bootstrap.to_csv(
        output_dir / "bootstrap_confidence_intervals.csv",
        index=False,
    )

    summary = {
        "model": "C_H_P",
        "model_type": "multiclass",
        "components": n_components,
        "samples": len(X),
        "balanced_accuracy_mean": result.fold_metrics[
            "balanced_accuracy"
        ].mean(),
        "balanced_accuracy_sd": result.fold_metrics[
            "balanced_accuracy"
        ].std(),
        "macro_roc_auc_mean_fold": result.fold_metrics[
        "macro_roc_auc_ovr"
        ].mean(),
    }

    print("\nMulticlass cross-validation summary:")
    print(result.summary_metrics.to_string(index=False))

    print("\nMulticlass bootstrap confidence intervals:")
    print(bootstrap.to_string(index=False))

    return summary


def run_primary_permutation_tests(X, groups, patient_ids):
    """Run four primary one-component patient-level permutation tests."""

    permutation_rows = []
    models = []

    for group1, group2 in COMPARISONS:
        comparison = f"{group1}_vs_{group2}"
        mask = groups.isin([group1, group2])

        models.append(
            (
                comparison,
                X.loc[mask],
                groups.loc[mask],
                patient_ids.loc[mask],
                "binary",
            )
        )

    models.append(
        ("C_H_P", X, groups, patient_ids, "multiclass")
    )

    for model_name, X_model, groups_model, ids_model, model_type in models:
        print("\\n" + "-" * 60)
        print(f"Permutation testing: {model_name}")
        print(f"Model type: {model_type}")
        print(f"Permutations: {N_PERMUTATIONS}")

        checkpoint_path = (
            OUTPUT_DIR
            / "checkpoints"
            / f"permutation_{model_name}_1component.csv"
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        result = run_permutation_test(
            X=X_model,
            groups=groups_model,
            model_type=model_type,
            n_components=PRIMARY_COMPONENTS,
            n_splits=N_SPLITS,
            n_repeats=N_REPEATS,
            n_permutations=N_PERMUTATIONS,
            random_state=RANDOM_STATE,
            checkpoint_path=checkpoint_path,
            resume=True,
            patient_ids=ids_model,
        )

        model_output = (
            OUTPUT_DIR / model_name / "1_component"
        )
        model_output.mkdir(parents=True, exist_ok=True)

        result.permutation_results.to_csv(
            model_output / "permutation_test.csv",
            index=False,
        )

        permutation_rows.append(
            {
                "model": model_name,
                "model_type": model_type,
                "observed_balanced_accuracy": result.observed_statistic,
                "permutation_pvalue": result.pvalue,
                "n_permutations": result.n_completed,
                "checkpoint": str(checkpoint_path),
                "patient_aware": True,
            }
        )

        print(f"Observed statistic: {result.observed_statistic:.4f}")
        print(f"Permutation p-value: {result.pvalue:.4f}")
        print(f"Completed permutations: {result.n_completed}")

    permutation_summary = pd.DataFrame(permutation_rows)

    permutation_summary["holm_adjusted_pvalue"] = holm_adjust(
        permutation_summary.set_index("model")["permutation_pvalue"]
    ).reindex(permutation_summary["model"]).values

    permutation_summary["significant_holm_0.05"] = (
        permutation_summary["holm_adjusted_pvalue"] < 0.05
    )

    permutation_summary.to_csv(
        OUTPUT_DIR / "primary_permutation_summary.csv",
        index=False,
    )

    return permutation_summary


def main():
    """Run patient-aware binary and multiclass PLS-DA validation."""

    global DATA_PATH
    global OUTPUT_DIR
    global N_SPLITS
    global N_REPEATS
    global N_BOOTSTRAP
    global N_PERMUTATIONS
    global CONFIDENCE_LEVEL
    global RANDOM_STATE
    global COMPONENT_SETTINGS
    global PRIMARY_COMPONENTS

    parser = argparse.ArgumentParser(
        description="Run patient-aware PLS-DA validation."
    )
    parser.add_argument("--input", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--patient-id-column", default=PATIENT_ID_COLUMN)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--n-repeats", type=int, default=N_REPEATS)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--confidence-level", type=float, default=CONFIDENCE_LEVEL)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--components",
        type=int,
        nargs="+",
        default=list(COMPONENT_SETTINGS),
    )
    parser.add_argument("--primary-components", type=int, default=PRIMARY_COMPONENTS)

    args = parser.parse_args()

    DATA_PATH = args.input
    OUTPUT_DIR = args.output_dir
    N_SPLITS = args.n_splits
    N_REPEATS = args.n_repeats
    N_BOOTSTRAP = args.n_bootstrap
    N_PERMUTATIONS = args.n_permutations
    CONFIDENCE_LEVEL = args.confidence_level
    RANDOM_STATE = args.random_state
    COMPONENT_SETTINGS = tuple(args.components)
    PRIMARY_COMPONENTS = args.primary_components

    if PRIMARY_COMPONENTS not in COMPONENT_SETTINGS:
        raise ValueError(
            "Primary components must be included in component settings."
        )

    if N_SPLITS < 2 or N_REPEATS < 1:
        raise ValueError("Cross-validation splits/repeats are invalid.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_metabolomics_data(DATA_PATH)

    X = dataset["X"]
    groups = dataset["groups"]
    metadata = dataset["metadata"]

    if args.patient_id_column not in metadata.columns:
        raise ValueError(
            f"Patient ID column not found: {args.patient_id_column!r}"
        )

    patient_ids = metadata[args.patient_id_column]

    if not (
        X.index.equals(groups.index)
        and X.index.equals(patient_ids.index)
    ):
        raise ValueError(
            "X, groups, and patient IDs must have identical sample indices."
        )

    if patient_ids.isna().any():
        raise ValueError("Patient IDs contain missing values.")

    config = {
        "input_dataset": str(DATA_PATH),
        "output_directory": str(OUTPUT_DIR),
        "patient_id_column": args.patient_id_column,
        "patient_aware_cross_validation": True,
        "patient_level_permutation": True,
        "models": ["C_vs_H", "C_vs_P", "H_vs_P", "C_H_P"],
        "component_settings": list(COMPONENT_SETTINGS),
        "primary_components": PRIMARY_COMPONENTS,
        "cross_validation": {
            "folds": N_SPLITS,
            "repeats": N_REPEATS,
        },
        "bootstrap": {
            "iterations": N_BOOTSTRAP,
            "confidence_level": CONFIDENCE_LEVEL,
            "resampling_unit": "out-of-fold predictions",
        },
        "permutation": {
            "iterations": N_PERMUTATIONS,
            "multiple_testing_correction": "Holm",
            "number_of_tests": 4,
            "checkpoint_directory": str(OUTPUT_DIR / "checkpoints"),
        },
        "random_state": RANDOM_STATE,
    }

    config_path = OUTPUT_DIR / "plsda_validation_config.json"
    config_path.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    print("=" * 75)
    print("PATIENT-AWARE PLS-DA VALIDATION")
    print("=" * 75)
    print(f"Samples: {len(X)}")
    print(f"Metabolites: {X.shape[1]}")
    print(f"Unique patients: {patient_ids.nunique()}")
    print("\\nGroup counts:")
    print(groups.value_counts().sort_index())

    all_summaries = []

    for n_components in COMPONENT_SETTINGS:
        print("\\n" + "=" * 75)
        print(f"VALIDATION: {n_components} COMPONENT(S)")
        print("=" * 75)

        for group1, group2 in COMPARISONS:
            comparison = f"{group1}_vs_{group2}"
            mask = groups.isin([group1, group2])

            X_pair = X.loc[mask]
            groups_pair = groups.loc[mask]
            ids_pair = patient_ids.loc[mask]

            output_dir = (
                OUTPUT_DIR / comparison / f"{n_components}_component"
            )
            output_dir.mkdir(parents=True, exist_ok=True)

            print("\\n" + "-" * 60)
            print(f"Validating {comparison}")
            print(f"Components: {n_components}")
            print(f"Samples: {len(X_pair)}")

            summary = run_binary_validation(
                X_pair,
                groups_pair,
                ids_pair,
                comparison,
                n_components,
                output_dir,
            )
            all_summaries.append(summary)

        multiclass_output = (
            OUTPUT_DIR / "C_H_P" / f"{n_components}_component"
        )
        multiclass_output.mkdir(parents=True, exist_ok=True)

        summary = run_multiclass_validation(
            X,
            groups,
            patient_ids,
            n_components,
            multiclass_output,
        )
        all_summaries.append(summary)

    pd.DataFrame(all_summaries).to_csv(
        OUTPUT_DIR / "cross_validation_summary_all_models.csv",
        index=False,
    )

    print("\\n" + "=" * 75)
    print("PRIMARY ONE-COMPONENT PATIENT-LEVEL PERMUTATION TESTS")
    print("=" * 75)

    permutation_summary = run_primary_permutation_tests(
        X, groups, patient_ids
    )

    print(permutation_summary.to_string(index=False))

    marker = OUTPUT_DIR / "validation_complete.txt"
    marker.write_text(
        "Patient-aware PLS-DA validation completed successfully.\\n",
        encoding="utf-8",
    )

    print("\\nPLS-DA VALIDATION COMPLETED")
    print(f"Results saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
