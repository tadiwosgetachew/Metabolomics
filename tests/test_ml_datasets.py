
"""Tests for metabolomics ML comparison dataset construction."""

import numpy as np
import pandas as pd
import pytest

from metabolomics.machine_learning.datasets import (
    ComparisonDataset,
    prepare_comparison_dataset,
    prepare_comparison_from_loaded_data,
)


@pytest.fixture
def example_data():
    index = [f"sample_{i:03d}" for i in range(1, 13)]

    X = pd.DataFrame(
        {
            "metabolite_a": np.arange(1, 13, dtype=float),
            "metabolite_b": np.arange(13, 25, dtype=float),
        },
        index=index,
    )

    metadata = pd.DataFrame(
        {
            "Groups": ["C"] * 4 + ["H"] * 4 + ["P"] * 4,
            "Patient   ID": [f"P{i}" for i in range(1, 13)],
            "Age at  Consent": [40] * 12,
        },
        index=index,
    )

    return X, metadata


def test_crc_vs_healthy_dataset(example_data):
    X, metadata = example_data

    result = prepare_comparison_dataset(
        X, metadata, "C_vs_H"
    )

    assert isinstance(result, ComparisonDataset)
    assert result.comparison == "C_vs_H"
    assert result.positive_group == "C"
    assert result.negative_group == "H"
    assert result.n_samples == 8
    assert result.n_features == 2
    assert result.n_patients == 8
    assert result.class_counts == {0: 4, 1: 4}
    assert set(result.y.unique()) == {0, 1}

    assert (result.y.loc[result.X.index[:4]] == 1).all()
    assert (result.y.loc[result.X.index[4:]] == 0).all()


def test_crc_vs_polyp_dataset(example_data):
    X, metadata = example_data

    result = prepare_comparison_dataset(
        X, metadata, "C_vs_P"
    )

    assert result.comparison == "C_vs_P"
    assert result.n_samples == 8
    assert result.class_counts == {0: 4, 1: 4}


def test_non_comparison_samples_are_excluded(example_data):
    X, metadata = example_data

    result = prepare_comparison_dataset(
        X, metadata, "C_vs_H"
    )

    assert "sample_009" not in result.X.index
    assert "sample_010" not in result.X.index
    assert "sample_011" not in result.X.index
    assert "sample_012" not in result.X.index


def test_sample_alignment_is_preserved(example_data):
    X, metadata = example_data

    result = prepare_comparison_dataset(
        X, metadata, "C_vs_H"
    )

    assert result.X.index.equals(result.y.index)
    assert result.X.index.equals(result.patient_ids.index)


def test_patient_counts_are_reported(example_data):
    X, metadata = example_data

    metadata["Patient   ID"] = [
        "p1", "p1", "p2", "p2",
        "p3", "p3", "p4", "p4",
        "p5", "p5", "p6", "p6",
    ]

    result = prepare_comparison_dataset(
        X, metadata, "C_vs_H"
    )

    assert result.patient_counts == {0: 2, 1: 2}


def test_unsupported_comparison_is_rejected(example_data):
    X, metadata = example_data

    with pytest.raises(ValueError, match="Unsupported comparison"):
        prepare_comparison_dataset(
            X, metadata, "H_vs_P"
        )


def test_misaligned_metadata_is_rejected(example_data):
    X, metadata = example_data

    metadata = metadata.iloc[::-1]

    with pytest.raises(ValueError, match="identical sample indexes"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_missing_patient_ids_are_rejected(example_data):
    X, metadata = example_data
    metadata.loc[metadata.index[0], "Patient   ID"] = np.nan

    with pytest.raises(ValueError, match="Patient IDs cannot be missing"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_missing_group_labels_are_rejected(example_data):
    X, metadata = example_data
    metadata.loc[metadata.index[0], "Groups"] = np.nan

    with pytest.raises(ValueError, match="Group labels cannot be missing"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_missing_required_metadata_is_rejected(example_data):
    X, metadata = example_data
    metadata = metadata.drop(columns=["Patient   ID"])

    with pytest.raises(ValueError, match="Required metadata columns"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_infinite_features_are_rejected(example_data):
    X, metadata = example_data
    X.iloc[0, 0] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_negative_features_are_rejected(example_data):
    X, metadata = example_data
    X.iloc[0, 0] = -1

    with pytest.raises(ValueError, match="negative"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_all_missing_feature_is_rejected(example_data):
    X, metadata = example_data
    X["empty"] = np.nan

    with pytest.raises(ValueError, match="Entirely missing"):
        prepare_comparison_dataset(
            X, metadata, "C_vs_H"
        )


def test_loaded_data_entry_point(example_data):
    X, metadata = example_data
    data = {"X": X, "metadata": metadata}

    result = prepare_comparison_from_loaded_data(
        data, "C_vs_H"
    )

    assert result.n_samples == 8
    assert result.comparison == "C_vs_H"
