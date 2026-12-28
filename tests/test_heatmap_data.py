
import numpy as np
import pandas as pd
import pytest

from metabolomics.exploratory.heatmap import prepare_heatmap_data


@pytest.fixture
def synthetic_data():
    """Create a small reproducible metabolomics dataset."""

    rng = np.random.default_rng(42)

    sample_ids = [f"sample_{i:02d}" for i in range(12)]

    metabolite_names = [
        "Metabolite_A",
        "Metabolite_B",
        "Metabolite_C",
        "Metabolite_D",
        "Metabolite_E",
        "Metabolite_F",
    ]

    values = rng.lognormal(
        mean=2.0,
        sigma=0.5,
        size=(12, 6),
    )

    # Give features different variances so top-N selection is testable.
    values[:, 0] *= 1
    values[:, 1] *= 2
    values[:, 2] *= 3
    values[:, 3] *= 4
    values[:, 4] *= 5
    values[:, 5] *= 6

    X = pd.DataFrame(
        values,
        index=sample_ids,
        columns=metabolite_names,
    )

    groups = pd.Series(
        ["C"] * 4 + ["H"] * 4 + ["P"] * 4,
        index=sample_ids,
        name="Groups",
    )

    return X, groups


def test_all_metabolites_are_selected(synthetic_data):
    X, groups = synthetic_data

    result = prepare_heatmap_data(
        X=X,
        groups=groups,
        scaling="zscore",
    )

    assert result.values.shape == (12, 6)
    assert result.selection_method == "all_metabolites"
    assert set(result.selected_metabolites) == set(X.columns)


@pytest.mark.parametrize("top_n", [3, 5])
def test_top_n_variable_metabolites(synthetic_data, top_n):
    X, groups = synthetic_data

    result = prepare_heatmap_data(
        X=X,
        groups=groups,
        top_n=top_n,
        scaling="zscore",
    )

    expected = (
        X.var()
        .sort_values(ascending=False)
        .head(top_n)
        .index
    )

    assert result.values.shape == (12, top_n)
    assert result.selection_method == f"top_{top_n}_variable"
    assert set(result.selected_metabolites) == set(expected)


def test_pairwise_group_filtering(synthetic_data):
    X, groups = synthetic_data

    result = prepare_heatmap_data(
        X=X,
        groups=groups,
        group1="C",
        group2="H",
        scaling="zscore",
    )

    assert result.values.shape == (8, 6)
    assert set(result.groups.unique()) == {"C", "H"}
    assert len(result.groups) == 8
    assert result.values.index.equals(result.groups.index)


def test_pairwise_top_n_selection(synthetic_data):
    X, groups = synthetic_data

    result = prepare_heatmap_data(
        X=X,
        groups=groups,
        group1="C",
        group2="P",
        top_n=3,
        scaling="zscore",
    )

    assert result.values.shape == (8, 3)
    assert set(result.groups.unique()) == {"C", "P"}


def test_zscore_scaling(synthetic_data):
    X, groups = synthetic_data

    result = prepare_heatmap_data(
        X=X,
        groups=groups,
        scaling="zscore",
    )

    # Each metabolite should have approximately zero mean
    # after Z-score scaling.
    means = result.values.mean(axis=0)

    assert np.allclose(means.values, 0.0, atol=1e-7)


def test_unscaled_data(synthetic_data):
    X, groups = synthetic_data

    result = prepare_heatmap_data(
        X=X,
        groups=groups,
        scaling="none",
    )

    pd.testing.assert_frame_equal(result.values, X)


def test_invalid_top_n_raises_error(synthetic_data):
    X, groups = synthetic_data

    with pytest.raises(ValueError):
        prepare_heatmap_data(
            X=X,
            groups=groups,
            top_n=0,
        )


def test_invalid_group_raises_error(synthetic_data):
    X, groups = synthetic_data

    with pytest.raises(ValueError):
        prepare_heatmap_data(
            X=X,
            groups=groups,
            group1="C",
            group2="UNKNOWN",
        )
