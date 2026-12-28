
import numpy as np
import pandas as pd
import pytest

from metabolomics.pathway.msea import (
    validate_msea_results,
    prepare_msea_results,
    load_msea_results,
    compare_msea_results,
    summarize_msea_results,
)


@pytest.fixture
def sample_msea():
    return pd.DataFrame({
        "Metabolite Set": [
            "Colorectal cancer",
            "Schizophrenia",
            "Epilepsy",
        ],
        "total": [54, 101, 15],
        "expected": [0.0252, 0.0472, 0.0112],
        "hits": [7, 6, 6],
        "Raw p": [5.16e-17, 1.96e-12, 2.98e-16],
        "Holm p": [1.44e-14, 5.46e-10, 8.29e-14],
        "FDR": [1.44e-14, 2.74e-10, 2.78e-14],
    })


def test_validate_msea_results(sample_msea):
    result = validate_msea_results(sample_msea)

    assert len(result) == 3
    assert "Metabolite Set" in result.columns


def test_prepare_msea_results(sample_msea):
    result = prepare_msea_results(sample_msea)

    assert "Enrichment Ratio" in result.columns
    assert "-log10(p)" in result.columns
    assert "-log10(FDR)" in result.columns
    assert "Significant" in result.columns

    assert result.loc[0, "Significant"]
    assert result.loc[0, "Enrichment Ratio"] == pytest.approx(
        7 / 0.0252
    )


def test_normalizes_metabolite_set_column(sample_msea):
    sample_msea = sample_msea.rename(
        columns={"Metabolite Set": "Metabolite set"}
    )

    result = validate_msea_results(sample_msea)

    assert "Metabolite Set" in result.columns


def test_normalizes_holm_adjust_column(sample_msea):
    sample_msea = sample_msea.rename(
        columns={"Holm p": "Holm adjust"}
    )

    result = validate_msea_results(sample_msea)

    assert "Holm p" in result.columns


def test_rejects_missing_required_column(sample_msea):
    sample_msea = sample_msea.drop(columns=["FDR"])

    with pytest.raises(ValueError, match="missing required columns"):
        validate_msea_results(sample_msea)


def test_rejects_invalid_probability(sample_msea):
    sample_msea.loc[0, "Raw p"] = 1.5

    with pytest.raises(ValueError, match="Raw p"):
        validate_msea_results(sample_msea)


def test_rejects_zero_expected_hits(sample_msea):
    sample_msea.loc[0, "expected"] = 0

    with pytest.raises(ValueError, match="expected"):
        validate_msea_results(sample_msea)


def test_rejects_duplicate_metabolite_sets(sample_msea):
    sample_msea.loc[1, "Metabolite Set"] = "Colorectal cancer"

    with pytest.raises(ValueError, match="Duplicate"):
        validate_msea_results(sample_msea)


def test_rejects_missing_values(sample_msea):
    sample_msea.loc[0, "hits"] = np.nan

    with pytest.raises(ValueError, match="non-numeric"):
        validate_msea_results(sample_msea)


def test_invalid_alpha(sample_msea):
    with pytest.raises(ValueError, match="alpha"):
        prepare_msea_results(sample_msea, alpha=1.0)


def test_summarize_msea_results(sample_msea):
    result = summarize_msea_results(sample_msea)

    assert result["total_metabolite_sets"] == 3
    assert result["significant_sets"] == 3
    assert result["non_significant_sets"] == 0
    assert result["top_metabolite_set"] == "Colorectal cancer"


def test_compare_msea_results(sample_msea):
    second = sample_msea.copy()
    second.loc[0, "hits"] = 10

    result = compare_msea_results(sample_msea, second)

    assert len(result) == 3
    assert "FDR_C_vs_H" in result.columns
    assert "FDR_C_vs_P" in result.columns
    assert result["_merge"].eq("both").all()


def test_load_msea_results(tmp_path, sample_msea):
    filepath = tmp_path / "msea_test.csv"
    sample_msea.to_csv(filepath, index=False)

    result = load_msea_results(filepath)

    assert len(result) == 3
    assert "Enrichment Ratio" in result.columns


def test_load_missing_file(tmp_path):
    filepath = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_msea_results(filepath)
