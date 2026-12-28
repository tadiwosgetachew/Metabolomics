
import numpy as np
import pandas as pd
import pytest

from metabolomics.validation.plsda_validation import validate_plsda


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(42)

    n = 60
    X = pd.DataFrame(
        rng.normal(size=(n, 8)),
        columns=[f"metabolite_{i}" for i in range(8)],
        index=[f"sample_{i}" for i in range(n)],
    )

    groups = pd.Series(
        ["C"] * 30 + ["H"] * 30,
        index=X.index,
        name="Groups",
    )

    X.loc[groups == "C", "metabolite_0"] += 2
    X.loc[groups == "H", "metabolite_1"] += 2

    return X, groups


def test_validation_returns_expected_predictions(binary_data):
    X, groups = binary_data

    result = validate_plsda(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
        n_permutations=3,
    )

    assert len(result.predictions) == len(X)
    assert set(result.predictions["true_label"]) == {"C", "H"}
    assert np.isfinite(result.predictions["score"]).all()


def test_validation_returns_fold_metrics(binary_data):
    X, groups = binary_data

    result = validate_plsda(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
        n_permutations=2,
    )

    assert len(result.fold_metrics) == 6
    assert "balanced_accuracy" in result.fold_metrics.columns
    assert "roc_auc" in result.fold_metrics.columns


def test_validation_returns_roc_curve(binary_data):
    X, groups = binary_data

    result = validate_plsda(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
        n_permutations=2,
    )

    assert {"false_positive_rate", "true_positive_rate"}.issubset(
        result.roc_curve.columns
    )

    assert result.roc_curve["false_positive_rate"].iloc[0] == 0
    assert result.roc_curve["true_positive_rate"].iloc[0] == 0


def test_validation_returns_vip_stability(binary_data):
    X, groups = binary_data

    result = validate_plsda(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
        n_permutations=2,
    )

    assert len(result.vip_stability) == X.shape[1]
    assert "mean_vip" in result.vip_stability.columns
    assert "vip_gt_1_frequency" in result.vip_stability.columns

    assert result.vip_stability["vip_gt_1_frequency"].between(
        0, 1
    ).all()


def test_validation_returns_permutation_pvalue(binary_data):
    X, groups = binary_data

    result = validate_plsda(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
        n_permutations=5,
    )

    assert 0 < result.permutation_pvalue <= 1
    assert len(result.permutation_results) == 5


def test_validation_rejects_multiclass_data(binary_data):
    X, groups = binary_data

    groups = groups.copy()
    groups.iloc[0] = "P"

    with pytest.raises(ValueError, match="exactly two groups"):
        validate_plsda(
            X,
            groups,
            n_splits=3,
            n_repeats=2,
            n_permutations=0,
        )
