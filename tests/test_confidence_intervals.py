
import numpy as np
import pandas as pd
import pytest

from metabolomics.validation.confidence_intervals import (
    bootstrap_binary_metrics,
    bootstrap_multiclass_metrics,
)


def test_binary_bootstrap_returns_expected_metrics():
    y_true = np.array(["C", "C", "C", "H", "H", "H"])
    y_score = np.array([-1.0, -0.8, 0.2, 0.5, 0.8, 1.0])

    result = bootstrap_binary_metrics(
        y_true,
        y_score,
        positive_label="H",
        n_bootstrap=100,
        random_state=42,
    )

    assert "roc_auc" in result["metric"].values
    assert "balanced_accuracy" in result["metric"].values
    assert (result["ci_lower"] <= result["ci_upper"]).all()


def test_binary_bootstrap_is_reproducible():
    y_true = np.array(["C", "C", "H", "H"])
    y_score = np.array([-1.0, -0.5, 0.5, 1.0])

    first = bootstrap_binary_metrics(
        y_true, y_score, "H", n_bootstrap=50, random_state=42
    )
    second = bootstrap_binary_metrics(
        y_true, y_score, "H", n_bootstrap=50, random_state=42
    )

    pd.testing.assert_frame_equal(first, second)


def test_binary_bootstrap_rejects_multiclass_labels():
    with pytest.raises(ValueError):
        bootstrap_binary_metrics(
            ["C", "H", "P"],
            [-1.0, 0.5, 1.0],
            positive_label="H",
            n_bootstrap=10,
        )


def test_multiclass_bootstrap_returns_class_metrics():
    y_true = np.array(["C", "H", "P"] * 4)

    scores = pd.DataFrame(
        {
            "C": [0.8, 0.1, 0.1] * 4,
            "H": [0.1, 0.8, 0.1] * 4,
            "P": [0.1, 0.1, 0.8] * 4,
        }
    )

    result = bootstrap_multiclass_metrics(
        y_true,
        scores,
        n_bootstrap=100,
        random_state=42,
    )

    metrics = set(result["metric"])

    assert "macro_roc_auc" in metrics
    assert "balanced_accuracy" in metrics
    assert "roc_auc_C" in metrics
    assert "roc_auc_H" in metrics
    assert "roc_auc_P" in metrics
    assert "sensitivity_C" in metrics


def test_multiclass_bootstrap_rejects_mismatched_classes():
    y_true = np.array(["C", "H", "P"])

    scores = pd.DataFrame(
        {
            "C": [0.8, 0.1, 0.1],
            "H": [0.1, 0.8, 0.1],
            "X": [0.1, 0.1, 0.8],
        }
    )

    with pytest.raises(ValueError):
        bootstrap_multiclass_metrics(y_true, scores, n_bootstrap=10)
