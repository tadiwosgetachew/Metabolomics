
from types import SimpleNamespace

import pandas as pd
import pytest

import metabolomics.machine_learning.signatures as signatures


@pytest.fixture
def training_data():
    X = pd.DataFrame(
        {
            "metabolite_a": [1.0, 1.2, 1.1, 4.0, 4.2, 4.1],
            "metabolite_b": [2.0, 2.1, 2.2, 2.0, 2.1, 2.2],
            "metabolite_c": [1.0, 1.1, 1.2, 3.0, 3.1, 3.2],
        },
        index=[f"sample_{i}" for i in range(6)],
    )

    groups = pd.Series(
        ["C", "C", "C", "H", "H", "H"],
        index=X.index,
        name="Groups",
    )

    return X, groups


def install_fake_analysis(monkeypatch):
    """Replace the two analysis functions with deterministic test results."""

    def fake_run_plsda(X, groups, **kwargs):
        return SimpleNamespace(
            vip_scores=pd.Series(
                {
                    "metabolite_a": 1.5,
                    "metabolite_b": 1.3,
                    "metabolite_c": 0.8,
                },
                name="VIP",
            )
        )

    def fake_differential_analysis(
        X, groups, group1, group2, **kwargs
    ):
        return pd.DataFrame(
            {
                "metabolite": [
                    "metabolite_a",
                    "metabolite_b",
                    "metabolite_c",
                ],
                "pvalue_adj": [0.01, 0.20, 0.001],
            }
        )

    monkeypatch.setattr(signatures, "run_plsda", fake_run_plsda)
    monkeypatch.setattr(
        signatures,
        "run_differential_analysis",
        fake_differential_analysis,
    )


def test_selects_only_metabolites_passing_both_criteria(
    training_data, monkeypatch
):
    install_fake_analysis(monkeypatch)
    X, groups = training_data

    result = signatures.select_biological_signature(
        X,
        groups,
        "C",
        "H",
    )

    assert result.selected_features == ["metabolite_a"]
    assert result.n_selected == 1
    assert not result.is_empty

    assert result.combined_results.loc[
        result.combined_results["metabolite"] == "metabolite_a",
        "signature_selected",
    ].iloc[0]


def test_vip_and_fdr_are_independent_requirements(
    training_data, monkeypatch
):
    install_fake_analysis(monkeypatch)
    X, groups = training_data

    result = signatures.select_biological_signature(
        X,
        groups,
        "C",
        "H",
    )

    combined = result.combined_results.set_index("metabolite")

    # High VIP but not significant after FDR.
    assert combined.loc["metabolite_b", "vip_selected"]
    assert not combined.loc["metabolite_b", "fdr_selected"]

    # Significant after FDR but VIP does not exceed the threshold.
    assert not combined.loc["metabolite_c", "vip_selected"]
    assert combined.loc["metabolite_c", "fdr_selected"]


def test_empty_signature_raises_by_default(
    training_data, monkeypatch
):
    install_fake_analysis(monkeypatch)
    X, groups = training_data

    with pytest.raises(
        signatures.EmptyBiologicalSignatureError,
        match="No metabolites passed",
    ):
        signatures.select_biological_signature(
            X,
            groups,
            "C",
            "H",
            vip_threshold=2.0,
        )


def test_empty_signature_can_be_returned_explicitly(
    training_data, monkeypatch
):
    install_fake_analysis(monkeypatch)
    X, groups = training_data

    result = signatures.select_biological_signature(
        X,
        groups,
        "C",
        "H",
        vip_threshold=2.0,
        empty_policy="allow",
    )

    assert result.is_empty
    assert result.n_selected == 0
    assert result.selected_features == []


def test_rejects_misaligned_training_indexes(
    training_data, monkeypatch
):
    install_fake_analysis(monkeypatch)
    X, groups = training_data

    groups = groups.sample(frac=1, random_state=42)

    with pytest.raises(ValueError, match="identical indexes"):
        signatures.select_biological_signature(
            X,
            groups,
            "C",
            "H",
        )


def test_rejects_unexpected_groups(
    training_data, monkeypatch
):
    install_fake_analysis(monkeypatch)
    X, groups = training_data

    groups.iloc[0] = "P"

    with pytest.raises(ValueError, match="exactly the two requested groups"):
        signatures.select_biological_signature(
            X,
            groups,
            "C",
            "H",
        )
