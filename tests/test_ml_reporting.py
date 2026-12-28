
"""Tests for metabolomics machine-learning reporting."""

import json

import pandas as pd
import pytest

from metabolomics.machine_learning.nested_cv import NestedCVResult
from metabolomics.machine_learning.signature_cv import SignatureCVResult
from metabolomics.machine_learning.reporting import (
    _build_curve_data,
    build_performance_comparison,
    build_reporting_tables,
    export_comparison_report,
    export_cv_report,
)


@pytest.fixture
def nested_result():
    return NestedCVResult(
        fold_metrics=pd.DataFrame(
            [
                {
                    "fold": 1,
                    "repeat": 1,
                    "roc_auc": 0.85,
                    "balanced_accuracy": 0.80,
                    "sensitivity": 0.75,
                    "specificity": 0.85,
                    "n_selected_features": 5,
                },
                {
                    "fold": 2,
                    "repeat": 1,
                    "roc_auc": 0.90,
                    "balanced_accuracy": 0.85,
                    "sensitivity": 0.80,
                    "specificity": 0.90,
                    "n_selected_features": 6,
                },
            ]
        ),
        predictions=pd.DataFrame(
            [
                {
                    "fold": 1,
                    "repeat": 1,
                    "sample_id": "S1",
                    "patient_id": "P1",
                    "y_true": 1,
                    "y_pred": 1,
                    "probability_positive": 0.9,
                }
            ]
        ),
        feature_frequency=pd.DataFrame(
            [
                {
                    "feature": "Metabolite_A",
                    "selected_folds": 2,
                    "selection_frequency": 1.0,
                }
            ]
        ),
        best_parameters=pd.DataFrame(
            [
                {
                    "fold": 1,
                    "repeat": 1,
                    "best_params": {"k": 10},
                }
            ]
        ),
        summary=pd.DataFrame(
            [
                {
                    "metric": "roc_auc",
                    "mean": 0.875,
                    "std": 0.035,
                    "n_folds": 2,
                },
                {
                    "metric": "balanced_accuracy",
                    "mean": 0.825,
                    "std": 0.035,
                    "n_folds": 2,
                },
                {
                    "metric": "sensitivity",
                    "mean": 0.775,
                    "std": 0.035,
                    "n_folds": 2,
                },
                {
                    "metric": "specificity",
                    "mean": 0.875,
                    "std": 0.035,
                    "n_folds": 2,
                },
            ]
        ),
    )


@pytest.fixture
def signature_result():
    return SignatureCVResult(
        fold_metrics=pd.DataFrame(
            [
                {
                    "fold": 1,
                    "repeat": 1,
                    "roc_auc": 0.80,
                    "balanced_accuracy": 0.75,
                    "sensitivity": 0.70,
                    "specificity": 0.80,
                    "n_selected_features": 2,
                }
            ]
        ),
        predictions=pd.DataFrame(
            [
                {
                    "fold": 1,
                    "repeat": 1,
                    "sample_id": "S1",
                    "patient_id": "P1",
                    "y_true": 1,
                    "y_pred": 1,
                    "probability_positive": 0.8,
                }
            ]
        ),
        feature_frequency=pd.DataFrame(
            [
                {
                    "feature": "Metabolite_B",
                    "selected_folds": 1,
                    "selection_frequency": 1.0,
                }
            ]
        ),
        fold_signatures=pd.DataFrame(
            [
                {
                    "fold": 1,
                    "repeat": 1,
                    "metabolite": "Metabolite_B",
                    "vip": 1.5,
                    "pvalue_adj": 0.02,
                }
            ]
        ),
        summary=pd.DataFrame(
            [
                {
                    "metric": "roc_auc",
                    "mean": 0.80,
                    "std": float("nan"),
                    "n_folds": 1,
                },
                {
                    "metric": "balanced_accuracy",
                    "mean": 0.75,
                    "std": float("nan"),
                    "n_folds": 1,
                },
                {
                    "metric": "sensitivity",
                    "mean": 0.70,
                    "std": float("nan"),
                    "n_folds": 1,
                },
                {
                    "metric": "specificity",
                    "mean": 0.80,
                    "std": float("nan"),
                    "n_folds": 1,
                },
            ]
        ),
    )


# ---------------------------------------------------------------------
# Reporting table construction
# ---------------------------------------------------------------------


def test_build_reporting_tables_for_nested_cv(nested_result):
    tables = build_reporting_tables(nested_result)

    assert set(tables) == {
        "summary",
        "fold_metrics",
        "predictions",
        "feature_frequency",
        "best_parameters",
        "confusion_matrix_counts",
        "confusion_matrix_normalized",
    }


def test_build_reporting_tables_for_signature_cv(signature_result):
    tables = build_reporting_tables(signature_result)

    assert set(tables) == {
        "summary",
        "fold_metrics",
        "predictions",
        "feature_frequency",
        "confusion_matrix_counts",
        "confusion_matrix_normalized",
        "fold_signatures",
    }


def test_empty_signature_table_is_supported(signature_result):
    signature_result.fold_signatures = pd.DataFrame()

    tables = build_reporting_tables(signature_result)

    assert tables["fold_signatures"].empty


def test_performance_comparison_combines_results(
    nested_result,
    signature_result,
):
    comparison = build_performance_comparison(
        {
            "C_vs_H": nested_result,
            "C_vs_P_signature": signature_result,
        }
    )

    assert len(comparison) == 8

    assert set(comparison["analysis"]) == {
        "C_vs_H",
        "C_vs_P_signature",
    }

    assert set(comparison["metric"]) == {
        "roc_auc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
    }


# ---------------------------------------------------------------------
# Nested CV report exports
# ---------------------------------------------------------------------


def test_export_nested_cv_report_creates_files(
    nested_result,
    tmp_path,
):
    paths = export_cv_report(
        nested_result,
        tmp_path,
        "C_vs_H",
        metadata={
            "comparison": "C_vs_H",
            "random_state": 42,
        },
    )

    # Tabular exports.
    assert paths["summary"].exists()
    assert paths["fold_metrics"].exists()
    assert paths["predictions"].exists()
    assert paths["feature_frequency"].exists()
    assert paths["best_parameters"].exists()

    # Workbook and metadata.
    assert paths["workbook"].exists()
    assert paths["metadata"].exists()

    # Confusion matrix CSV tables.
    assert paths["confusion_matrix_counts"].exists()
    assert paths["confusion_matrix_normalized"].exists()

    # Confusion matrix figures: PNG and Plotly JSON.
    assert paths["confusion_matrix_counts_repeat_1_png"].exists()
    assert paths[
        "confusion_matrix_counts_repeat_1_plotly_json"
    ].exists()

    assert paths["confusion_matrix_normalized_repeat_1_png"].exists()
    assert paths[
        "confusion_matrix_normalized_repeat_1_plotly_json"
    ].exists()

    metadata = json.loads(
        paths["metadata"].read_text(encoding="utf-8")
    )

    assert metadata["analysis"] == "C_vs_H"
    assert metadata["method"] == "nested_cv"
    assert metadata["metadata"]["random_state"] == 42

    # Old duplicate aliases are intentionally not exported.
    assert "confusion_matrix_counts_repeat_1" not in paths
    assert "confusion_matrix_normalized_repeat_1" not in paths


def test_export_signature_cv_report_creates_files(
    signature_result,
    tmp_path,
):
    paths = export_cv_report(
        signature_result,
        tmp_path,
        "C_vs_P_signature",
    )

    assert paths["fold_signatures"].exists()
    assert paths["workbook"].exists()
    assert paths["confusion_matrix_counts"].exists()
    assert paths["confusion_matrix_normalized"].exists()

    workbook = pd.ExcelFile(paths["workbook"])

    assert "fold_signatures" in workbook.sheet_names
    assert "confusion_matrix_counts" in workbook.sheet_names
    assert "confusion_matrix_normalized" in workbook.sheet_names


# ---------------------------------------------------------------------
# Comparison report exports
# ---------------------------------------------------------------------


def test_export_comparison_report(
    nested_result,
    signature_result,
    tmp_path,
):
    paths = export_comparison_report(
        {
            "C_vs_H": nested_result,
            "C_vs_P": signature_result,
        },
        tmp_path,
    )

    assert paths["comparison_csv"].exists()
    assert paths["comparison_workbook"].exists()

    exported = pd.read_csv(paths["comparison_csv"])

    assert len(exported) == 8


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------


def test_empty_results_mapping_raises():
    with pytest.raises(ValueError, match="non-empty mapping"):
        build_performance_comparison({})


def test_invalid_report_prefix_raises(nested_result, tmp_path):
    with pytest.raises(ValueError, match="letters, numbers"):
        export_cv_report(
            nested_result,
            tmp_path,
            "../unsafe",
        )


def test_invalid_summary_schema_raises(nested_result):
    nested_result.summary = pd.DataFrame(
        {
            "metric": ["roc_auc"],
            "mean": [0.8],
        }
    )

    with pytest.raises(ValueError, match="missing columns"):
        build_reporting_tables(nested_result)


# ---------------------------------------------------------------------
# Confusion matrix tests
# ---------------------------------------------------------------------


def test_confusion_matrix_tables_have_all_four_cells(nested_result):
    tables = build_reporting_tables(nested_result)

    counts = tables["confusion_matrix_counts"]
    normalized = tables["confusion_matrix_normalized"]

    assert len(counts) == 4
    assert len(normalized) == 4

    assert set(counts["actual_class"]) == {0, 1}
    assert set(counts["predicted_class"]) == {0, 1}

    assert counts["count"].sum() == len(
        nested_result.predictions
    )

    assert set(normalized.columns) == {
        "repeat",
        "actual_class",
        "predicted_class",
        "proportion",
    }


def test_confusion_matrix_export_creates_png_and_csv(
    nested_result,
    tmp_path,
):
    paths = export_cv_report(
        nested_result,
        tmp_path,
        "C_vs_H",
    )

    # CSV tables.
    assert paths["confusion_matrix_counts"].exists()
    assert paths["confusion_matrix_normalized"].exists()

    assert paths["confusion_matrix_counts"].suffix == ".csv"
    assert paths["confusion_matrix_normalized"].suffix == ".csv"

    # PNG figures.
    counts_png = paths[
        "confusion_matrix_counts_repeat_1_png"
    ]
    normalized_png = paths[
        "confusion_matrix_normalized_repeat_1_png"
    ]

    assert counts_png.exists()
    assert normalized_png.exists()

    assert counts_png.suffix == ".png"
    assert normalized_png.suffix == ".png"

    # Plotly JSON figures.
    assert paths[
        "confusion_matrix_counts_repeat_1_plotly_json"
    ].exists()

    assert paths[
        "confusion_matrix_normalized_repeat_1_plotly_json"
    ].exists()


# ---------------------------------------------------------------------
# Multi-format reporting tests
# ---------------------------------------------------------------------


def test_multiformat_report_exports(nested_result, tmp_path):
    # Ensure both classes are represented so valid ROC and PR curves exist.
    extra = nested_result.predictions.iloc[[0]].copy()

    extra["sample_id"] = "S2"
    extra["patient_id"] = "P2"
    extra["y_true"] = 0
    extra["y_pred"] = 0
    extra["probability_positive"] = 0.15

    nested_result.predictions = pd.concat(
        [
            nested_result.predictions,
            extra,
        ],
        ignore_index=True,
    )

    paths = export_cv_report(
        nested_result,
        tmp_path,
        "C_vs_H",
    )

    # Files supported by the current reporting implementation.
    expected_files = (
        # ROC.
        "roc_png",
        "roc_html",
        "roc_plotly_json",

        # Precision-recall.
        "pr_png",
        "pr_html",
        "pr_plotly_json",

        # Fold metrics.
        "fold_metrics_png",
        "fold_metrics_plotly_json",

        # Metric summary.
        "metric_summary_png",
        "metric_summary_plotly_json",

        # Feature frequency.
        "feature_frequency_png",
        "feature_frequency_html",
        "feature_frequency_plotly_json",

        # Confusion matrices.
        "confusion_matrix_counts_repeat_1_png",
        "confusion_matrix_counts_repeat_1_plotly_json",
        "confusion_matrix_normalized_repeat_1_png",
        "confusion_matrix_normalized_repeat_1_plotly_json",
    )

    for key in expected_files:
        assert key in paths, f"Missing export key: {key}"
        assert paths[key].exists(), f"Missing export file: {key}"

    # HTML exports must contain valid HTML documents.
    assert (
        "<html"
        in paths["roc_html"].read_text(
            encoding="utf-8"
        ).lower()
    )

    assert (
        "<html"
        in paths["pr_html"].read_text(
            encoding="utf-8"
        ).lower()
    )

    assert (
        "<html"
        in paths["feature_frequency_html"].read_text(
            encoding="utf-8"
        ).lower()
    )

    # Plotly JSON must contain figure data and layout.
    plotly_figure = json.loads(
        paths["roc_plotly_json"].read_text(
            encoding="utf-8"
        )
    )

    assert "data" in plotly_figure
    assert "layout" in plotly_figure

    # Obsolete SVG and redundant HTML exports must not be present.
    assert not any(
        key.endswith("_svg")
        for key in paths
    )

    assert "fold_metrics_html" not in paths
    assert "metric_summary_html" not in paths
    assert "confusion_matrix_counts_repeat_1_html" not in paths


def test_curve_builder_keeps_repeats_separate(nested_result):
    predictions = nested_result.predictions.copy()

    negative = predictions.iloc[[0]].copy()
    negative["sample_id"] = "S2"
    negative["y_true"] = 0
    negative["y_pred"] = 0
    negative["probability_positive"] = 0.1

    predictions = pd.concat(
        [
            predictions,
            negative,
        ],
        ignore_index=True,
    )

    # Add a second repeat with a separate copy of the observations.
    second_repeat = predictions.copy()
    second_repeat["repeat"] = 2

    predictions = pd.concat(
        [
            predictions,
            second_repeat,
        ],
        ignore_index=True,
    )

    roc, pr = _build_curve_data(predictions)

    assert set(roc) == {1, 2}
    assert set(pr) == {1, 2}


def test_comparison_report_exports_plotly_formats(
    nested_result,
    signature_result,
    tmp_path,
):
    paths = export_comparison_report(
        {
            "C_vs_H": nested_result,
            "C_vs_P_signature": signature_result,
        },
        tmp_path,
    )

    # Core comparison outputs.
    assert paths["comparison_csv"].exists()
    assert paths["comparison_workbook"].exists()
    assert paths["comparison_json"].exists()

    # ROC-AUC comparison: PNG, Plotly JSON, and HTML.
    assert paths["comparison_roc_auc_png"].exists()
    assert paths["comparison_roc_auc_plotly_json"].exists()
    assert paths["comparison_roc_auc_html"].exists()

    # Other metrics receive PNG and Plotly JSON.
    assert paths["comparison_balanced_accuracy_png"].exists()
    assert paths[
        "comparison_balanced_accuracy_plotly_json"
    ].exists()

    assert paths["comparison_sensitivity_png"].exists()
    assert paths[
        "comparison_sensitivity_plotly_json"
    ].exists()

    assert paths["comparison_specificity_png"].exists()
    assert paths[
        "comparison_specificity_plotly_json"
    ].exists()

    # Comparison HTML is intentionally limited to ROC-AUC
    # and average precision.
    assert "comparison_balanced_accuracy_html" not in paths
    assert "comparison_sensitivity_html" not in paths
    assert "comparison_specificity_html" not in paths

    # SVG exports are no longer generated.
    assert not any(
        key.endswith("_svg")
        for key in paths
    )
