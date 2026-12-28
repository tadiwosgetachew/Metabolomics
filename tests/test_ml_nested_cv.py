
import numpy as np
import pandas as pd
import pytest

from metabolomics.machine_learning.datasets import ComparisonDataset
from metabolomics.machine_learning.nested_cv import (
    NestedCVResult,
    _default_parameter_grid,
    _make_splits,
    run_nested_cross_validation,
)


@pytest.fixture
def synthetic_dataset():
    rng = np.random.default_rng(42)

    n_per_class = 30
    n_samples = 2 * n_per_class
    n_features = 12

    y = pd.Series(
        [0] * n_per_class + [1] * n_per_class,
        name="class_label",
    )

    X = pd.DataFrame(
        rng.lognormal(mean=1.0, sigma=0.5, size=(n_samples, n_features)),
        columns=[f"metabolite_{i}" for i in range(n_features)],
    )

    # Add a reproducible signal to the first two features.
    X.loc[y == 1, "metabolite_0"] *= 2.5
    X.loc[y == 1, "metabolite_1"] *= 2.0

    X.index = pd.Index(
        [f"sample_{i:03d}" for i in range(n_samples)],
        name="sample_id",
    )
    y.index = X.index

    patient_ids = pd.Series(
        [f"patient_{i:03d}" for i in range(n_samples)],
        index=X.index,
        name="patient_id",
    )

    return ComparisonDataset(
        X=X,
        y=y,
        patient_ids=patient_ids,
        comparison="C_vs_H",
        positive_group="C",
        negative_group="H",
    )


def test_default_parameter_grids_are_feasible():
    kbest_grid = _default_parameter_grid(
        "select_k_best",
        n_features=12,
        comparison="C_vs_H",
    )
    assert all(
        1 <= value <= 12
        for value in kbest_grid[0]["select_k_best__k"]
    )

    rfe_grid = _default_parameter_grid(
        "rfe",
        n_features=12,
        comparison="C_vs_H",
    )
    assert all(
        1 <= value <= 12
        for value in rfe_grid[0]["rfe__n_features_to_select"]
    )

    combined_grid = _default_parameter_grid(
        "select_k_best_rfe",
        n_features=12,
        comparison="C_vs_H",
    )

    for candidate in combined_grid:
        k = candidate["select_k_best__k"][0]

        assert all(
            1 <= value <= k
            for value in candidate["rfe__n_features_to_select"]
        )


def test_patient_aware_splits_have_no_patient_overlap():
    rng = np.random.default_rng(10)

    patient_labels = np.array([0] * 12 + [1] * 12)
    patient_ids = np.repeat(
        [f"patient_{i:02d}" for i in range(24)],
        2,
    )

    y = pd.Series(np.repeat(patient_labels, 2))
    X = pd.DataFrame(
        rng.lognormal(size=(48, 5)),
        columns=[f"feature_{i}" for i in range(5)],
    )
    patient_ids = pd.Series(patient_ids, index=X.index)

    splits = _make_splits(
        X=X,
        y=y,
        patient_ids=patient_ids,
        n_splits=3,
        n_repeats=1,
        random_state=42,
    )

    assert len(splits) == 3

    for train_indices, test_indices in splits:
        train_patients = set(patient_ids.iloc[train_indices])
        test_patients = set(patient_ids.iloc[test_indices])

        assert train_patients.isdisjoint(test_patients)


def test_nested_cv_returns_expected_results(synthetic_dataset):
    result = run_nested_cross_validation(
        dataset=synthetic_dataset,
        selection="select_k_best",
        n_outer_splits=3,
        n_outer_repeats=1,
        n_inner_splits=2,
        random_state=42,
        param_grid={"select_k_best__k": [3, 5]},
        rf_n_estimators=20,
        rfe_n_estimators=10,
        n_jobs=1,
    )

    assert isinstance(result, NestedCVResult)
    assert result.n_outer_folds == 3

    assert len(result.fold_metrics) == 3
    assert len(result.predictions) == len(synthetic_dataset.X)

    assert set(result.predictions["y_true"].unique()) == {0, 1}
    assert result.predictions["probability_positive"].between(0, 1).all()

    assert {
        "roc_auc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
    }.issubset(result.fold_metrics.columns)

    assert {
        "feature",
        "selected_folds",
        "selection_frequency",
    }.issubset(result.feature_frequency.columns)

    assert result.feature_frequency["selection_frequency"].between(
        0, 1
    ).all()

    assert len(result.best_parameters) == 3
    expected_metrics = {
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "npv",
        "f1_score",
        "mcc",
}

    assert len(result.summary) == 10
    assert set(result.summary["metric"]) == expected_metrics

    assert {
        "metric",
        "mean",
        "std",
        "n_folds",
        "total_folds",
        "coverage",
    }.issubset(result.summary.columns)

    assert (result.summary["n_folds"] <= 3).all()
    assert (result.summary["total_folds"] == 3).all()
    assert result.summary["coverage"].between(0, 1).all()


def test_nested_cv_rejects_invalid_selection(synthetic_dataset):
    with pytest.raises(ValueError, match="Unsupported selection"):
        run_nested_cross_validation(
            dataset=synthetic_dataset,
            selection="invalid",
        )


def test_nested_cv_rejects_invalid_fold_counts(synthetic_dataset):
    with pytest.raises(ValueError, match="n_outer_splits"):
        run_nested_cross_validation(
            dataset=synthetic_dataset,
            selection="select_k_best",
            n_outer_splits=1,
        )

def test_nested_cv_rejects_invalid_calibration_splits(synthetic_dataset):
    with pytest.raises(ValueError, match="n_calibration_splits"):
        run_nested_cross_validation(
            dataset=synthetic_dataset,
            selection="select_k_best",
            n_calibration_splits=1,
        )


@pytest.mark.parametrize("value", [2.5, True, "5"])
def test_nested_cv_rejects_non_integer_calibration_splits(
    synthetic_dataset,
    value,
):
    with pytest.raises(TypeError, match="n_calibration_splits"):
        run_nested_cross_validation(
            dataset=synthetic_dataset,
            selection="select_k_best",
            n_calibration_splits=value,
        )