
import numpy as np
import pandas as pd
import pytest

from metabolomics.analysis import (
    run_pairwise_analysis,
    summarize_pairwise_candidates,
)


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)

    groups = pd.Series(
        ["C"] * 12 + ["H"] * 12 + ["P"] * 12,
        index=[f"sample_{i}" for i in range(36)],
        name="Groups",
    )

    X = pd.DataFrame(
        rng.lognormal(mean=2, sigma=0.4, size=(36, 8)),
        index=groups.index,
        columns=[f"Metabolite_{i}" for i in range(8)],
    )

    # Introduce group differences.
    X.loc[groups == "C", "Metabolite_0"] *= 3
    X.loc[groups == "P", "Metabolite_1"] *= 2

    return X, groups


def test_pairwise_analysis_returns_three_comparisons(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)

    assert set(results) == {
        "C_vs_H",
        "C_vs_P",
        "H_vs_P",
    }


def test_pairwise_plsda_uses_one_component(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)

    for result in results.values():
        assert result.plsda.scores.shape[1] == 1


def test_pairwise_sample_counts(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)

    assert results["C_vs_H"].plsda.scores.shape[0] == 24
    assert results["C_vs_P"].plsda.scores.shape[0] == 24
    assert results["H_vs_P"].plsda.scores.shape[0] == 24


def test_integrated_results_contain_vip_and_fdr(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)

    for result in results.values():
        assert "VIP" in result.integrated.columns
        assert "pvalue_adj" in result.integrated.columns
        assert "candidate_class" in result.integrated.columns


def test_candidate_classifications_are_valid(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)

    allowed = {
        "high_priority_candidate",
        "plsda_important_only",
        "differential_significant_only",
        "neither",
    }

    for result in results.values():
        assert set(result.integrated["candidate_class"]).issubset(allowed)


def test_high_priority_candidates_meet_both_thresholds(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)

    for result in results.values():
        candidates = result.candidates

        assert (candidates["VIP"] > 1.0).all()
        assert (candidates["pvalue_adj"] < 0.05).all()


def test_summary_has_one_row_per_comparison(sample_data):
    X, groups = sample_data

    results = run_pairwise_analysis(X, groups)
    summary = summarize_pairwise_candidates(results)

    assert len(summary) == 3
    assert "high_priority_candidates" in summary.columns


def test_invalid_comparison_raises(sample_data):
    X, groups = sample_data

    with pytest.raises(ValueError):
        run_pairwise_analysis(
            X,
            groups,
            comparisons=(("C", "Unknown"),),
        )


def test_misaligned_indices_raise():
    X = pd.DataFrame(
        {"M1": [1.0, 2.0, 3.0, 4.0]},
        index=["a", "b", "c", "d"],
    )

    groups = pd.Series(
        ["C", "C", "H", "H"],
        index=["a", "b", "c", "wrong"],
    )

    with pytest.raises(ValueError):
        run_pairwise_analysis(X, groups)
