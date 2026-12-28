
import pandas as pd
import pytest

from metabolomics.pathway.network import (
    load_pathway_network,
    summarize_pathway_network,
)


@pytest.fixture
def sample_network():
    return pd.DataFrame({
        "Pathway": [
            "Alanine metabolism",
            "Biotin metabolism",
            "Purine metabolism",
        ],
        "Total": [28, 10, 20],
        "Expected": [0.30, 0.11, 0.22],
        "Hits": [7, 2, 3],
        "Pval": [1e-8, 0.02, 0.20],
        "FDR": [3e-7, 0.04, 0.30],
    })


def save_network(tmp_path, dataframe):
    filepath = tmp_path / "network.csv"
    dataframe.to_csv(filepath, index=False)
    return filepath


def test_load_pathway_network(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)

    result = load_pathway_network(filepath)

    assert len(result) == 3
    assert "pathway" in result.columns
    assert "raw_p" in result.columns
    assert "fdr" in result.columns
    assert "significant_fdr" in result.columns


def test_preserves_original_statistics(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)

    result = load_pathway_network(filepath)

    assert result.loc[0, "raw_p"] == pytest.approx(1e-8)
    assert result.loc[0, "fdr"] == pytest.approx(3e-7)
    assert result.loc[0, "hits"] == 7


def test_fdr_classification(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)

    result = load_pathway_network(filepath, alpha=0.05)

    assert result["significant_fdr"].tolist() == [
        True, True, False
    ]


def test_custom_alpha(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)

    result = load_pathway_network(filepath, alpha=0.01)

    assert result["significant_fdr"].tolist() == [
        True, False, False
    ]


def test_records_analysis_provenance(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)

    result = load_pathway_network(filepath)

    assert result["analysis_type"].eq(
        "functional_pathway_network"
    ).all()
    assert result["comparison"].eq("C_vs_P").all()
    assert result["database"].eq("KEGG").all()
    assert result["software"].eq("MetaboAnalyst 6.0").all()
    assert result["organism"].eq("Homo sapiens").all()
    assert result["genome_build"].eq("GRCh38").all()
    assert result["source_file"].eq("network.csv").all()


def test_invalid_alpha(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)

    for alpha in [0, 1, -0.1, 1.1]:
        with pytest.raises(ValueError, match="alpha"):
            load_pathway_network(filepath, alpha=alpha)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pathway_network(tmp_path / "missing.csv")


def test_empty_file(tmp_path):
    filepath = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(filepath, index=False)

    with pytest.raises(ValueError, match="empty"):
        load_pathway_network(filepath)


def test_missing_required_column(tmp_path, sample_network):
    sample_network = sample_network.drop(columns=["Pval"])
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="Missing required"):
        load_pathway_network(filepath)


def test_duplicate_pathway_names(tmp_path, sample_network):
    sample_network.loc[1, "Pathway"] = (
        sample_network.loc[0, "Pathway"]
    )
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="Duplicate"):
        load_pathway_network(filepath)


def test_empty_pathway_name(tmp_path, sample_network):
    sample_network.loc[0, "Pathway"] = "   "
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="empty strings"):
        load_pathway_network(filepath)


def test_non_numeric_value(tmp_path, sample_network):
    sample_network["Pval"] = sample_network["Pval"].astype(object)
    sample_network.loc[0, "Pval"] = "invalid"
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="non-numeric"):
        load_pathway_network(filepath)


def test_probability_out_of_range(tmp_path, sample_network):
    sample_network.loc[0, "FDR"] = 1.5
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="between 0 and 1"):
        load_pathway_network(filepath)


def test_negative_expected_hits(tmp_path, sample_network):
    sample_network.loc[0, "Expected"] = -0.1
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="cannot be negative"):
        load_pathway_network(filepath)


def test_hits_cannot_exceed_total(tmp_path, sample_network):
    sample_network.loc[0, "Hits"] = 30
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="cannot exceed"):
        load_pathway_network(filepath)


def test_fractional_hits_are_rejected(tmp_path, sample_network):
    sample_network["Hits"] = sample_network["Hits"].astype(float)
    sample_network.loc[0, "Hits"] = 2.5
    filepath = save_network(tmp_path, sample_network)

    with pytest.raises(ValueError, match="integer counts"):
        load_pathway_network(filepath)


def test_summary(tmp_path, sample_network):
    filepath = save_network(tmp_path, sample_network)
    results = load_pathway_network(filepath)

    summary = summarize_pathway_network(results)

    assert summary["total_pathways"] == 3
    assert summary["significant_fdr"] == 2
    assert summary["non_significant_fdr"] == 1
    assert summary["top_fdr_pathway"] == "Alanine metabolism"
    assert summary["lowest_fdr"] == pytest.approx(3e-7)
    assert summary["alpha"] == pytest.approx(0.05)


def test_summary_with_no_significant_pathways(
    tmp_path, sample_network
):
    sample_network["FDR"] = [0.10, 0.20, 0.30]

    filepath = save_network(tmp_path, sample_network)
    results = load_pathway_network(filepath)

    summary = summarize_pathway_network(results)

    assert summary["significant_fdr"] == 0
    assert summary["top_fdr_pathway"] is None


def test_summary_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing columns"):
        summarize_pathway_network(
            pd.DataFrame({"pathway": ["A"]})
        )
