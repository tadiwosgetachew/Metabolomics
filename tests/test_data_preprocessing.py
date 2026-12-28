
from pathlib import Path

import numpy as np
import pandas as pd
import pytest



PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "CRC raw data for SUR analysis_ updated with patient ID.xlsx"
)


from metabolomics.data import (
    load_data,
    identify_metabolites,
    load_metabolomics_data,
    prepare_dataset,
)
from metabolomics.data import (
    load_metabolomics_data,
    prepare_dataset,
)

from metabolomics.preprocessing import (
    impute_missing_values,
    log_transform,
    preprocess_data,
    scale_data,
)


def test_real_workbook_exists():
    assert DATA_FILE.exists(), f"Workbook not found: {DATA_FILE}"


def test_real_workbook_loads_and_splits():
    data = load_metabolomics_data(DATA_FILE)

    assert data["raw"].shape == (234, 124)
    assert data["X"].shape == (234, 113)
    assert data["metadata"].shape[0] == 234
    assert data["groups"].value_counts().to_dict() == {
        "H": 92,
        "P": 76,
        "C": 66,
    }
    assert not data["X"].isna().any().any()


def test_real_workbook_preprocesses():
    X = load_metabolomics_data(DATA_FILE)["X"]

    processed = preprocess_data(
        X,
        log_method="log2",
        imputation="median",
        scaling="standard",
    )

    assert processed.shape == X.shape
    assert np.isfinite(processed.to_numpy()).all()
    assert np.allclose(processed.mean().to_numpy(), 0, atol=1e-7)
    assert np.allclose(
        processed.std(ddof=0).to_numpy(),
        1,
        atol=1e-7,
    )


def test_imputation_only_when_needed():
    X = pd.DataFrame({
        "a": [1.0, np.nan, 3.0],
        "b": [2.0, 4.0, 6.0],
    })

    result = impute_missing_values(X)

    assert result.loc[1, "a"] == 2.0
    assert not result.isna().any().any()


def test_log_rejects_zero():
    with pytest.raises(ValueError):
        log_transform(pd.DataFrame({"a": [1.0, 0.0]}))


def test_pareto_and_no_scaling():
    X = pd.DataFrame({
        "a": [1.0, 4.0, 9.0],
        "b": [2.0, 2.0, 2.0],
    })

    pareto = scale_data(X, "pareto")

    assert np.isfinite(pareto.to_numpy()).all()

    pd.testing.assert_frame_equal(
        scale_data(X, "none"),
        X,
    )

def test_prepare_dataset_preserves_missing_values():
    raw = load_data(DATA_FILE)
    X, metadata = prepare_dataset(raw)

    assert X.index.is_unique
    assert "sample_id" in metadata.columns
    assert metadata["Patient   ID"].equals(
        raw["Patient   ID"]
    )


def test_prepare_dataset_rejects_infinite_values():
    raw = load_data(DATA_FILE).iloc[:3].copy()
    metabolite = identify_metabolites(raw)[0]

    raw.loc[raw.index[0], metabolite] = np.inf

    with pytest.raises(ValueError, match="Infinite"):
        prepare_dataset(raw)


def test_prepare_dataset_rejects_missing_groups():
    raw = load_data(DATA_FILE).iloc[:3].copy()

    raw.loc[raw.index[0], "Groups"] = np.nan

    with pytest.raises(ValueError, match="Missing sample group"):
        prepare_dataset(raw)


def test_identify_metabolites_rejects_missing_metadata():
    raw = load_data(DATA_FILE).drop(
        columns=["Groups"]
    )

    with pytest.raises(ValueError, match="metadata"):
        identify_metabolites(raw)


def test_log_transform_preserves_missing_values():
    X = pd.DataFrame({
        "a": [1.0, np.nan, 4.0],
    })

    result = log_transform(X, "log2")

    assert result.loc[0, "a"] == 0.0
    assert np.isnan(result.loc[1, "a"])
    assert result.loc[2, "a"] == 2.0


def test_imputation_rejects_all_missing_feature():
    X = pd.DataFrame({
        "a": [1.0, 2.0, 3.0],
        "b": [np.nan, np.nan, np.nan],
    })

    with pytest.raises(ValueError, match="only missing"):
        impute_missing_values(X)


def test_scaling_rejects_infinite_values():
    X = pd.DataFrame({
        "a": [1.0, np.inf, 3.0],
    })

    with pytest.raises(ValueError, match="infinite"):
        scale_data(X)


def test_pareto_scaling_handles_constant_features():
    X = pd.DataFrame({
        "variable": [1.0, 4.0, 9.0],
        "constant": [2.0, 2.0, 2.0],
    })

    result = scale_data(X, "pareto")

    assert np.isfinite(result.to_numpy()).all()
    assert np.allclose(result["constant"], 0)



def test_prepare_dataset_preserves_missing_values():
    raw = load_data(DATA_FILE)
    X, metadata = prepare_dataset(raw)

    # Sample IDs are the shared index.
    assert X.index.is_unique
    assert metadata.index.is_unique
    assert X.index.equals(metadata.index)
    assert X.index.name == "sample_id"
    assert metadata.index.name == "sample_id"

    # Metadata columns remain separate from sample identifiers.
    assert "sample_id" not in metadata.columns

    metabolite_cols = identify_metabolites(raw)
    assert X.isna().sum().sum() == raw[metabolite_cols].isna().sum().sum()
