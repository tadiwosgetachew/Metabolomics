
"""Data loading and validation for metabolomics datasets."""

from pathlib import Path

import numpy as np
import pandas as pd



GROUP_COLUMN = "Groups"
PATIENT_ID_COLUMN = "Patient   ID"

CLINICAL_COLUMNS = [
    "Age at  Consent",
    "Gender",
    "Smoking condition",
    "Drink   Alcohol?",
    "Diagnosis",
    "Stage",
    "Height [cm]",
    "Weight [kg]",
    "BMI [kg/mÂ²]",
]

METADATA_COLUMNS = [
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    *CLINICAL_COLUMNS,
]


def load_data(filepath, sheet_name="Sheet1"):
    """
    Load a raw metabolomics dataset from an Excel workbook.

    Parameters
    ----------
    filepath : str or pathlib.Path
        Path to the Excel workbook.
    sheet_name : str or int
        Worksheet name or position.

    Returns
    -------
    pandas.DataFrame
        Raw dataset.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}"
        )

    if not filepath.is_file():
        raise ValueError(
            f"Dataset path is not a file: {filepath}"
        )

    df = pd.read_excel(
        filepath,
        sheet_name=sheet_name,
    )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if not df.columns.is_unique:
        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate column names detected: {duplicates}"
        )

    return df


def identify_metabolites(df):
    """
    Identify numeric metabolite abundance columns.

    Metadata columns are excluded explicitly rather than
    relying on column positions.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if not df.columns.is_unique:
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    missing_metadata = [
        col for col in METADATA_COLUMNS
        if col not in df.columns
    ]

    if missing_metadata:
        raise ValueError(
            "Expected metadata columns missing: "
            f"{missing_metadata}"
        )

    metabolite_cols = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    if not metabolite_cols:
        raise ValueError(
            "No metabolite abundance columns found."
        )

    non_numeric = [
        col for col in metabolite_cols
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric metabolite columns: {non_numeric}"
        )

    return metabolite_cols



def prepare_dataset(df):
    """
    Separate metabolite abundances from sample metadata.

    Generates a unique sample identifier for every row.
    Uses the same sample identifiers as the index for X,
    metadata, and group labels.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    metabolite_cols = identify_metabolites(df)

    # Validate sample group labels.
    groups = df[GROUP_COLUMN]

    if groups.isna().any():
        raise ValueError("Missing sample group labels detected.")

    if groups.astype(str).str.strip().eq("").any():
        raise ValueError("Blank sample group labels detected.")

    # Generate unique sample-level identifiers.
    sample_ids = [
        f"sample_{i:04d}"
        for i in range(1, len(df) + 1)
    ]

    # Metabolite abundance matrix.
    X = df[metabolite_cols].copy()
    X.index = pd.Index(sample_ids, name="sample_id")

    # Sample and clinical metadata.
    metadata = df[METADATA_COLUMNS].copy()
    metadata.index = pd.Index(sample_ids, name="sample_id")

    # Reject infinite values, but preserve NaNs for imputation.
    values = X.to_numpy(dtype=float)

    if np.isinf(values).any():
        raise ValueError("Infinite metabolite abundance values detected.")

    if (X < 0).any().any():
        raise ValueError("Negative metabolite abundance detected.")

    return X, metadata



def load_metabolomics_data(
    filepath,
    sheet_name="Sheet1",
):
    """
    Complete data-loading entry point.

    Returns a dictionary containing:
        raw: Original dataset.
        X: Metabolite abundance matrix.
        metadata: Sample and clinical metadata.
        groups: Sample group labels.
    """
    raw = load_data(
        filepath,
        sheet_name=sheet_name,
    )

    X, metadata = prepare_dataset(raw)

    return {
        "raw": raw,
        "X": X,
        "metadata": metadata,
        "groups": metadata[GROUP_COLUMN],
    }
