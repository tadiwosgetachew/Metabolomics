
"""Tests for leakage-safe metabolomics ML pipelines."""

import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from metabolomics.machine_learning.pipelines import (
    build_classifier_pipeline,
    get_selected_feature_names,
)


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(80, 12)),
        columns=[f"metabolite_{i}" for i in range(12)],
    )

    y = pd.Series(
        np.array([0] * 40 + [1] * 40),
        index=X.index,
        name="class_label",
    )

    # Add a class-related signal to the first features.
    X.loc[y == 1, "metabolite_0"] += 2.0
    X.loc[y == 1, "metabolite_1"] += 1.5

    # Introduce missing values for the imputation step.
    X.loc[0, "metabolite_2"] = np.nan
    X.loc[1, "metabolite_3"] = np.nan

    return X, y


@pytest.mark.parametrize(
    "strategy,kwargs,expected_steps",
    [
        (
            "select_k_best",
            {"k_features": 6},
            {"imputer", "select_k_best", "classifier"},
        ),
        (
            "rfe",
            {"n_features_to_select": 4},
            {"imputer", "rfe", "classifier"},
        ),
        (
            "select_k_best_rfe",
            {
                "k_features": 8,
                "n_features_to_select": 4,
            },
            {"imputer", "select_k_best", "rfe", "classifier"},
        ),
    ],
)
def test_pipeline_construction(strategy, kwargs, expected_steps):
    pipeline = build_classifier_pipeline(
        n_features=12,
        selection=strategy,
        **kwargs,
    )

    assert isinstance(pipeline, Pipeline)
    assert set(pipeline.named_steps) == expected_steps


@pytest.mark.parametrize(
    "strategy,kwargs,expected_count",
    [
        ("select_k_best", {"k_features": 6}, 6),
        ("rfe", {"n_features_to_select": 4}, 4),
        (
            "select_k_best_rfe",
            {"k_features": 8, "n_features_to_select": 4},
            4,
        ),
    ],
)
def test_pipeline_fits_and_predicts(
    training_data,
    strategy,
    kwargs,
    expected_count,
):
    X, y = training_data

    pipeline = build_classifier_pipeline(
        n_features=X.shape[1],
        selection=strategy,
        random_state=42,
        rf_n_estimators=30,
        rfe_n_estimators=20,
        **kwargs,
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(y)
    assert set(np.unique(predictions)).issubset({0, 1})

    selected = get_selected_feature_names(
        pipeline,
        X.columns,
    )

    assert len(selected) == expected_count
    assert set(selected).issubset(set(X.columns))


def test_imputer_is_fitted_on_training_data_only(training_data):
    X, y = training_data

    # An extreme value is deliberately placed in the second partition.
    X_train = X.iloc[:60].copy()
    X_test = X.iloc[60:].copy()
    X_test.iloc[0, 2] = 1_000_000.0

    pipeline = build_classifier_pipeline(
        n_features=X.shape[1],
        selection="select_k_best",
        k_features=6,
        random_state=42,
        rf_n_estimators=20,
    )

    pipeline.fit(X_train, y.iloc[:60])

    training_median = X_train.median().iloc[2]

    assert pipeline.named_steps["imputer"].statistics_[2] == pytest.approx(
        training_median
    )

    assert pipeline.named_steps["imputer"].statistics_[2] != pytest.approx(
        X.median().iloc[2]
    )


def test_unsupported_strategy_is_rejected():
    with pytest.raises(ValueError, match="Unsupported selection strategy"):
        build_classifier_pipeline(
            n_features=10,
            selection="unknown",
        )


def test_invalid_k_features_is_rejected():
    with pytest.raises(ValueError, match="k_features"):
        build_classifier_pipeline(
            n_features=10,
            selection="select_k_best",
            k_features=11,
        )


def test_invalid_rfe_feature_count_is_rejected():
    with pytest.raises(ValueError, match="n_features_to_select"):
        build_classifier_pipeline(
            n_features=10,
            selection="rfe",
            n_features_to_select=0,
        )


def test_combined_selection_rejects_infeasible_rfe_count():
    with pytest.raises(ValueError, match="n_features_to_select"):
        build_classifier_pipeline(
            n_features=10,
            selection="select_k_best_rfe",
            k_features=5,
            n_features_to_select=6,
        )


def test_feature_extraction_rejects_unfitted_pipeline():
    pipeline = build_classifier_pipeline(
        n_features=5,
        selection="select_k_best",
        k_features=3,
    )

    with pytest.raises(ValueError, match="fitted"):
        get_selected_feature_names(
            pipeline,
            ["a", "b", "c", "d", "e"],
        )


def test_feature_extraction_rejects_wrong_feature_count(training_data):
    X, y = training_data

    pipeline = build_classifier_pipeline(
        n_features=X.shape[1],
        selection="rfe",
        n_features_to_select=4,
        rf_n_estimators=20,
        rfe_n_estimators=10,
    )

    pipeline.fit(X, y)

    with pytest.raises(ValueError, match="feature count"):
        get_selected_feature_names(
            pipeline,
            ["a", "b", "c"],
        )
