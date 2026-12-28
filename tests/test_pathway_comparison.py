
import pandas as pd
import pytest

from metabolomics.pathway.comparison import (
    compare_pathway_analyses,
    summarize_pathway_comparison,
)


@pytest.fixture
def sample_enrichment():
    return pd.DataFrame({
        "pathway": [
            "Alanine metabolism",
            "Biotin metabolism",
            "Purine metabolism",
            "Histidine metabolism",
            "Enrichment only",
        ],
        "total": [28, 10, 20, 15, 8],
        "expected": [0.30, 0.11, 0.22, 0.15, 0.08],
        "hits": [7, 2, 3, 4, 1],
        "raw_p": [1e-8, 0.02, 0.20, 0.001, 0.03],
        "fdr": [3e-7, 0.06, 0.30, 0.01, 0.03],
        "significant_fdr": [True, False, False, True, True],
    })


@pytest.fixture
def sample_network():
    return pd.DataFrame({
        "pathway": [
            "Alanine metabolism",
            "Biotin metabolism",
            "Purine metabolism",
            "Histidine metabolism",
            "Network only",
        ],
        "total": [28, 4, 20, 15, 12],
        "expected": [0.40, 0.05, 0.25, 0.12, 0.10],
        "hits": [7, 2, 3, 4, 2],
        "raw_p": [2e-8, 0.005, 0.25, 0.002, 0.01],
        "fdr": [5e-7, 0.02, 0.35, 0.015, 0.04],
        "significant_fdr": [True, True, False, True, True],
    })


def test_comparison_shared_pathways(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    assert len(result) == 6
    assert result["in_enrichment"].sum() == 5
    assert result["in_network"].sum() == 5
    assert result["hits_match"].dropna().all()


def test_comparison_retains_source_statistics(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    alanine = result.loc[
        result["pathway"] == "Alanine metabolism"
    ].iloc[0]

    assert alanine["fdr_enrichment"] == pytest.approx(3e-7)
    assert alanine["fdr_network"] == pytest.approx(5e-7)
    assert alanine["raw_p_enrichment"] == pytest.approx(1e-8)
    assert alanine["raw_p_network"] == pytest.approx(2e-8)


def test_detects_matching_and_mismatching_counts(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    alanine = result.loc[
        result["pathway"] == "Alanine metabolism"
    ].iloc[0]

    biotin = result.loc[
        result["pathway"] == "Biotin metabolism"
    ].iloc[0]

    assert alanine["hits_match"]
    assert alanine["total_match"]
    assert not alanine["expected_match"]

    assert biotin["hits_match"]
    assert not biotin["total_match"]
    assert not biotin["expected_match"]


def test_significance_agreement_categories(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    categories = result.set_index("pathway")[
        "significance_agreement"
    ]

    assert categories["Alanine metabolism"] == "Significant in both"
    assert categories["Biotin metabolism"] == "Network only"
    assert (
        categories["Purine metabolism"]
        == "Not significant in either"
    )
    assert (
        categories["Histidine metabolism"]
        == "Significant in both"
    )


def test_identifies_pathways_present_in_only_one_source(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    enrichment_only = result.loc[
        result["pathway"] == "Enrichment only"
    ].iloc[0]

    network_only = result.loc[
        result["pathway"] == "Network only"
    ].iloc[0]

    assert enrichment_only["in_enrichment"]
    assert not enrichment_only["in_network"]
    assert enrichment_only["significance_agreement"] == "not comparable"

    assert network_only["in_network"]
    assert not network_only["in_enrichment"]
    assert network_only["significance_agreement"] == "not comparable"


def test_calculates_source_specific_fdr_difference(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    alanine = result.loc[
        result["pathway"] == "Alanine metabolism"
    ].iloc[0]

    assert alanine[
        "fdr_difference_network_minus_enrichment"
    ] == pytest.approx(2e-7)


def test_comparison_summary(
    sample_enrichment, sample_network
):
    result = compare_pathway_analyses(
        sample_enrichment, sample_network
    )

    summary = summarize_pathway_comparison(result)

    assert summary["total_enrichment_pathways"] == 5
    assert summary["total_network_pathways"] == 5
    assert summary["shared_pathways"] == 4
    assert summary["enrichment_only_pathways"] == 1
    assert summary["network_only_pathways"] == 1
    assert summary["matching_hit_counts"] == 4
    assert summary["matching_pathway_totals"] == 3
    assert summary["matching_expected_hits"] == 0
    assert summary["significant_in_both"] == 2
    assert summary["not_significant_in_either"] == 1
    assert summary["significant_in_enrichment_only"] == 0
    assert summary["significant_in_network_only"] == 1
    assert summary["significance_concordance"] == pytest.approx(0.75)


def test_rejects_missing_required_columns(sample_enrichment):
    incomplete = sample_enrichment.drop(columns=["fdr"])

    with pytest.raises(ValueError, match="missing columns"):
        compare_pathway_analyses(
            incomplete, sample_enrichment
        )


def test_rejects_duplicate_pathway_names(
    sample_enrichment, sample_network
):
    sample_enrichment.loc[1, "pathway"] = (
        sample_enrichment.loc[0, "pathway"]
    )

    with pytest.raises(ValueError, match="duplicate"):
        compare_pathway_analyses(
            sample_enrichment, sample_network
        )


def test_comparison_with_no_shared_pathways():
    enrichment = pd.DataFrame({
        "pathway": ["A"],
        "total": [10],
        "expected": [0.1],
        "hits": [2],
        "raw_p": [0.01],
        "fdr": [0.02],
        "significant_fdr": [True],
    })

    network = pd.DataFrame({
        "pathway": ["B"],
        "total": [12],
        "expected": [0.2],
        "hits": [3],
        "raw_p": [0.02],
        "fdr": [0.03],
        "significant_fdr": [True],
    })

    result = compare_pathway_analyses(enrichment, network)
    summary = summarize_pathway_comparison(result)

    assert summary["shared_pathways"] == 0
    assert summary["enrichment_only_pathways"] == 1
    assert summary["network_only_pathways"] == 1
    assert summary["significance_concordance"] is None
    assert result["significance_agreement"].eq(
        "not comparable"
    ).all()


def test_rejects_missing_summary_columns():
    with pytest.raises(ValueError, match="Comparison results missing"):
        summarize_pathway_comparison(
            pd.DataFrame({"pathway": ["A"]})
        )
