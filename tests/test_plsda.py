
import numpy as np
import pandas as pd
import pytest

from metabolomics.exploratory.plsda import (
    run_plsda,
    calculate_vip,
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    n_per_group = 20
    n_features = 8

    groups = pd.Series(
        ["C"] * n_per_group
        + ["H"] * n_per_group
        + ["P"] * n_per_group,
        name="Groups",
    )

    X = pd.DataFrame(
        rng.normal(size=(60, n_features)),
        columns=[f"metabolite_{i}" for i in range(n_features)],
        index=[f"sample_{i}" for i in range(60)],
    )

    groups.index = X.index

    # Introduce group-related signal.
    X.loc[groups == "C", "metabolite_0"] += 2
    X.loc[groups == "H", "metabolite_1"] += 2
    X.loc[groups == "P", "metabolite_2"] += 2

    return X, groups


def test_plsda_output_dimensions(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(
        X,
        groups,
        n_components=2,
    )

    assert result.scores.shape == (60, 2)
    assert result.loadings.shape == (8, 2)
    assert result.vip_scores.shape == (8,)


def test_plsda_preserves_sample_index(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(X, groups)

    assert result.scores.index.equals(X.index)


def test_plsda_preserves_feature_names(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(X, groups)

    assert set(result.loadings.index) == set(X.columns)
    assert set(result.vip_scores.index) == set(X.columns)


def test_plsda_class_labels(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(X, groups)

    assert list(result.class_labels) == ["C", "H", "P"]


def test_vip_scores_are_finite(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(X, groups)

    assert np.isfinite(result.vip_scores).all()
    assert (result.vip_scores >= 0).all()


def test_calculate_vip_matches_model(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(X, groups)

    vip = calculate_vip(result.model)

    assert len(vip) == X.shape[1]
    assert np.isfinite(vip).all()


def test_plsda_handles_missing_values(synthetic_data):
    X, groups = synthetic_data

    X = X.copy()
    X.iloc[0, 0] = np.nan

    result = run_plsda(
        X,
        groups,
        missing_strategy="mean",
    )

    assert np.isfinite(result.scores.to_numpy()).all()


def test_plsda_rejects_misaligned_groups(synthetic_data):
    X, groups = synthetic_data

    groups = groups.copy()
    groups.index = [f"other_{i}" for i in range(len(groups))]

    with pytest.raises(ValueError):
        run_plsda(X, groups)


def test_plsda_rejects_single_class(synthetic_data):
    X, groups = synthetic_data

    single_group = pd.Series("C", index=X.index)

    with pytest.raises(ValueError):
        run_plsda(X, single_group)


def test_plsda_rejects_duplicate_feature_names(synthetic_data):
    X, groups = synthetic_data

    X = X.copy()
    X.columns = [
        "duplicate" if i < 2 else col
        for i, col in enumerate(X.columns)
    ]

    with pytest.raises(ValueError):
        run_plsda(X, groups)


def test_plsda_rejects_infinite_values(synthetic_data):
    X, groups = synthetic_data

    X = X.copy()
    X.iloc[0, 0] = np.inf

    with pytest.raises(ValueError):
        run_plsda(X, groups)


def test_vip_mean_squared_is_one(synthetic_data):
    X, groups = synthetic_data

    result = run_plsda(X, groups, n_components=2)

    # Standard VIP normalization property.
    assert np.isclose(
        np.mean(result.vip_scores.to_numpy() ** 2),
        1.0,
        atol=1e-6,
    )
