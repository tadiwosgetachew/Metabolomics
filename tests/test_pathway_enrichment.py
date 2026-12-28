
import pandas as pd
import pytest

from metabolomics.pathway.enrichment import (
    load_pathway_enrichment,
    summarize_pathway_enrichment,
)


@pytest.fixture
def sample_enrichment():
    return pd.DataFrame({
        "Pathway Name": [
            "Alanine metabolism",
            "Biotin metabolism",
            "Purine metabolism",
        ],
        "Total": [28, 10, 20],
        "Expected": [0.30, 0.11, 0.22],
        "Hits": [7, 2, 3],
        "Raw p": [1e-8, 0.02, 0.20],
        "Holm adjust": [3e-7, 0.08, 0.50],
        "FDR": [3e-7, 0.04, 0.30],
        "log(P)": [8.0, 1.7, 0.7],
        "Impact": [0.5, 0.2, 0.1],
    })


def save_enrichment(tmp_path, dataframe):
    filepath = tmp_path / "enrichment.csv"
    dataframe.to_csv(filepath, index=False)
    return filepath


def test_load_pathway_enrichment(tmp_path, sample_enrichment):
    filepath = save_enrichment(tmp_path, sample_enrichment)

    result = load_pathway_enrichment(filepath)

    assert len(result) == 3
    assert "pathway" in result.columns
    assert "raw_p" in result.columns
    assert "holm_adjust" in result.columns
    assert "fdr" in result.columns
    assert "log_p" in result.columns
    assert "impact" in result.columns


def test_preserves_original_statistics(tmp_path, sample_enrichment):
    filepath = save_enrichment(tmp_path, sample_enrichment)

    result = load_pathway_enrichment(filepath)

    assert result.loc[0, "raw_p"] == pytest.approx(1e-8)
    assert result.loc[0, "holm_adjust"] == pytest.approx(3e-7)
    assert result.loc[0, "fdr"] == pytest.approx(3e-7)
    assert result.loc[0, "hits"] == 7


def test_classifies_fdr_and_holm_independently(
    tmp_path, sample_enrichment
):
    filepath = save_enrichment(tmp_path, sample_enrichment)

    result = load_pathway_enrichment(filepath, alpha=0.05)

    assert result["significant_fdr"].tolist() == [
        True, True, False
    ]

    assert result["significant_holm"].tolist() == [
        True, False, False
    ]


def test_records_analysis_provenance(tmp_path, sample_enrichment):
    filepath = save_enrichment(tmp_path, sample_enrichment)

    result = load_pathway_enrichment(filepath)

    assert result["analysis_type"].eq(
        "conventional_pathway_enrichment"
    ).all()
    assert result["comparison"].eq("C_vs_P").all()
    assert result["database"].eq("KEGG").all()
    assert result["software"].eq("MetaboAnalyst 6.0").all()
    assert result["organism"].eq("Homo sapiens").all()
    assert result["genome_build"].eq("GRCh38").all()
    assert result["source_file"].eq("enrichment.csv").all()


def test_invalid_alpha(tmp_path, sample_enrichment):
    filepath = save_enrichment(tmp_path, sample_enrichment)

    for alpha in [0, 1, -0.1, 1.1]:
        with pytest.raises(ValueError, match="alpha"):
            load_pathway_enrichment(filepath, alpha=alpha)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pathway_enrichment(tmp_path / "missing.csv")


def test_empty_file(tmp_path):
    filepath = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(filepath, index=False)

    with pytest.raises(ValueError, match="empty"):
        load_pathway_enrichment(filepath)


def test_missing_required_column(tmp_path, sample_enrichment):
    sample_enrichment = sample_enrichment.drop(columns=["FDR"])
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="Missing required"):
        load_pathway_enrichment(filepath)


def test_duplicate_pathway_names(tmp_path, sample_enrichment):
    sample_enrichment.loc[1, "Pathway Name"] = (
        sample_enrichment.loc[0, "Pathway Name"]
    )
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="Duplicate"):
        load_pathway_enrichment(filepath)


def test_missing_pathway_name(tmp_path, sample_enrichment):
    sample_enrichment.loc[0, "Pathway Name"] = None
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="missing"):
        load_pathway_enrichment(filepath)


def test_non_numeric_value(tmp_path, sample_enrichment):
    sample_enrichment["Raw p"] = (
        sample_enrichment["Raw p"].astype(object)
    )
    sample_enrichment.loc[0, "Raw p"] = "invalid"
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="non-numeric"):
        load_pathway_enrichment(filepath)


def test_probability_out_of_range(tmp_path, sample_enrichment):
    sample_enrichment.loc[0, "FDR"] = 1.5
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="between 0 and 1"):
        load_pathway_enrichment(filepath)


def test_negative_pathway_total(tmp_path, sample_enrichment):
    sample_enrichment.loc[0, "Total"] = -1
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="cannot be negative"):
        load_pathway_enrichment(filepath)


def test_hits_cannot_exceed_total(tmp_path, sample_enrichment):
    sample_enrichment.loc[0, "Hits"] = 30
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="cannot exceed"):
        load_pathway_enrichment(filepath)


def test_fractional_pathway_counts_are_rejected(
    tmp_path, sample_enrichment
):
    sample_enrichment["Total"] = sample_enrichment["Total"].astype(float)
    sample_enrichment.loc[0, "Total"] = 28.5
    filepath = save_enrichment(tmp_path, sample_enrichment)

    with pytest.raises(ValueError, match="integer counts"):
        load_pathway_enrichment(filepath)


def test_summary(sample_enrichment, tmp_path):
    filepath = save_enrichment(tmp_path, sample_enrichment)
    results = load_pathway_enrichment(filepath)

    summary = summarize_pathway_enrichment(results)

    assert summary["total_pathways"] == 3
    assert summary["significant_fdr"] == 2
    assert summary["significant_holm"] == 1
    assert summary["non_significant_fdr"] == 1
    assert summary["top_fdr_pathway"] == "Alanine metabolism"
    assert summary["lowest_fdr"] == pytest.approx(3e-7)
    assert summary["alpha"] == pytest.approx(0.05)


def test_summary_with_no_significant_pathways(
    tmp_path, sample_enrichment
):
    sample_enrichment["FDR"] = [0.10, 0.20, 0.30]
    sample_enrichment["Holm adjust"] = [0.15, 0.25, 0.40]

    filepath = save_enrichment(tmp_path, sample_enrichment)
    results = load_pathway_enrichment(filepath)

    summary = summarize_pathway_enrichment(results)

    assert summary["significant_fdr"] == 0
    assert summary["significant_holm"] == 0
    assert summary["top_fdr_pathway"] is None


def test_summary_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing columns"):
        summarize_pathway_enrichment(
            pd.DataFrame({"pathway": ["A"]})
        )
