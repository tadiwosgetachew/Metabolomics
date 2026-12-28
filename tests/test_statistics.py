
import numpy as np
import pandas as pd
import pytest

from metabolomics.statistics import (
    adjust_pvalues,
    compare_groups,
    calculate_fold_change,
    calculate_log2_fold_change,
    identify_significant_metabolites,
    run_differential_analysis,
)


@pytest.fixture
def example_data():
    X = pd.DataFrame(
        {
            "Metabolite_A": [10, 11, 12, 20, 21, 22],
            "Metabolite_B": [5, 6, 5, 5, 6, 5],
        },
        index=[f"sample_{i}" for i in range(6)],
    )

    groups = pd.Series(
        ["H", "H", "H", "C", "C", "C"],
        index=X.index,
        name="Groups",
    )

    return X, groups


def test_adjust_pvalues_bh():
    pvalues = [0.01, 0.04, 0.03, 0.20]

    adjusted = adjust_pvalues(pvalues)

    expected = [0.04, 0.0533333333, 0.0533333333, 0.20]

    np.testing.assert_allclose(
        adjusted.to_numpy(),
        expected,
        rtol=1e-6,
    )


def test_adjust_pvalues_preserves_missing():
    adjusted = adjust_pvalues([0.01, np.nan, 0.04])

    assert np.isnan(adjusted.iloc[1])
    assert adjusted.iloc[0] == pytest.approx(0.02)
    assert adjusted.iloc[2] == pytest.approx(0.04)


def test_welch_group_comparison(example_data):
    X, groups = example_data

    result = compare_groups(
        X, groups, "C", "H", test="welch"
    )

    assert len(result) == 2
    assert result.loc[0, "group1"] == "C"
    assert result.loc[0, "group2"] == "H"
    assert result.loc[0, "mean_group1"] == 21


def test_mannwhitney_group_comparison(example_data):
    X, groups = example_data

    result = compare_groups(
        X, groups, "C", "H", test="mannwhitney"
    )

    assert len(result) == 2
    assert result["pvalue"].notna().all()


def test_calculate_fold_change():
    result = calculate_fold_change(
        [20, 30],
        [10, 15],
    )

    np.testing.assert_allclose(result, [2, 2])


def test_calculate_log2_fold_change():
    result = calculate_log2_fold_change(
        [20, 40],
        [10, 10],
    )

    np.testing.assert_allclose(result, [1, 2])


def test_fold_change_rejects_zero_without_pseudocount():
    with pytest.raises(ValueError):
        calculate_fold_change([10], [0])


def test_complete_differential_analysis(example_data):
    X, groups = example_data

    result = run_differential_analysis(
        X,
        groups,
        group1="C",
        group2="H",
    )

    expected_columns = {
        "metabolite",
        "pvalue",
        "pvalue_adj",
        "fold_change",
        "log2_fold_change",
        "significant",
        "test",
        "adjustment_method",
    }

    assert expected_columns.issubset(result.columns)
    assert len(result) == 2
    assert result["pvalue_adj"].between(0, 1).all()
    assert (result["fold_change"] > 0).all()


def test_identify_significant_metabolites():
    results = pd.DataFrame({
        "metabolite": ["A", "B", "C"],
        "pvalue_adj": [0.01, 0.20, 0.03],
    })

    significant = identify_significant_metabolites(
        results,
        alpha=0.05,
    )

    assert significant["metabolite"].tolist() == ["A", "C"]


def test_compare_groups_rejects_unknown_group(example_data):
    X, groups = example_data

    with pytest.raises(ValueError):
        compare_groups(X, groups, "CRC", "H")
