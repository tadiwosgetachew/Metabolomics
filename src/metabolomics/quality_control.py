
"""Quality-control utilities for metabolomics datasets.

These functions inspect the original dataset without modifying it.
Repeated patient IDs are reported, not automatically removed.
"""

import numpy as np
import pandas as pd

from .data import (
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    identify_metabolites,
)


def _validate_dataframe(df):
    """Validate the basic structure of an input dataset."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if not df.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")


def dataset_overview(df):
    """Return basic dataset dimensions and data-type information."""
    _validate_dataframe(df)

    return pd.DataFrame({
        "metric": [
            "Number of samples",
            "Number of variables",
            "Numeric columns",
            "Non-numeric columns",
            "Duplicate rows",
        ],
        "value": [
            len(df),
            len(df.columns),
            int(df.select_dtypes(include="number").shape[1]),
            int(df.select_dtypes(exclude="number").shape[1]),
            int(df.duplicated().sum()),
        ],
    })


def missingness_report(df):
    """Summarize missing values for every column."""
    _validate_dataframe(df)

    missing = df.isna().sum()

    report = pd.DataFrame({
        "column": missing.index,
        "missing_count": missing.values,
        "missing_percentage": (
            missing.values / len(df) * 100
        ),
    })

    return report.sort_values(
        "missing_percentage",
        ascending=False,
    ).reset_index(drop=True)


def duplicate_sample_report(df):
    """Identify exact duplicate rows without removing them."""
    _validate_dataframe(df)

    duplicate_mask = df.duplicated(keep=False)
    duplicates = df.loc[duplicate_mask].copy()

    return {
        "duplicate_row_count": int(df.duplicated().sum()),
        "affected_row_count": int(duplicate_mask.sum()),
        "duplicate_rows": duplicates,
    }


def repeated_patient_report(df):
    """Report patients represented by more than one row."""
    _validate_dataframe(df)

    if PATIENT_ID_COLUMN not in df.columns:
        raise ValueError(
            f"Patient ID column not found: {PATIENT_ID_COLUMN}"
        )

    patient_counts = (
        df[PATIENT_ID_COLUMN]
        .dropna()
        .value_counts()
        .rename_axis("patient_id")
        .reset_index(name="sample_count")
    )

    repeated = patient_counts.loc[
        patient_counts["sample_count"] > 1
    ].reset_index(drop=True)

    return {
        "unique_patient_count": int(
            df[PATIENT_ID_COLUMN].nunique()
        ),
        "missing_patient_id_count": int(
            df[PATIENT_ID_COLUMN].isna().sum()
        ),
        "repeated_patient_count": len(repeated),
        "repeated_patients": repeated,
    }


def group_sample_counts(df):
    """Count samples belonging to each study group."""
    _validate_dataframe(df)

    if GROUP_COLUMN not in df.columns:
        raise ValueError(
            f"Group column not found: {GROUP_COLUMN}"
        )

    return (
        df[GROUP_COLUMN]
        .value_counts(dropna=False)
        .rename_axis("group")
        .reset_index(name="sample_count")
    )


def metabolite_quality_report(df):
    """Assess missing, infinite, zero, negative and constant
    metabolite measurements.
    """
    _validate_dataframe(df)

    metabolite_columns = identify_metabolites(df)
    X = df[metabolite_columns]

    values = X.to_numpy(dtype=float)

    report = pd.DataFrame({
        "metabolite": metabolite_columns,
        "missing_count": X.isna().sum().values,
        "infinite_count": np.isinf(values).sum(axis=0),
        "zero_count": X.eq(0).sum().values,
        "negative_count": X.lt(0).sum().values,
        "unique_values": X.nunique(dropna=True).values,
        "constant_feature": (
            X.nunique(dropna=True).eq(1).values
        ),
    })

    return report


def run_quality_control(df):
    """Run all quality-control checks.

    Returns a dictionary of summary tables and reports.
    The input DataFrame is never modified.
    """
    _validate_dataframe(df)

    duplicate_report = duplicate_sample_report(df)
    patient_report = repeated_patient_report(df)

    metabolite_report = metabolite_quality_report(df)

    summary = {
        "sample_count": len(df),
        "column_count": len(df.columns),
        "metabolite_count": len(identify_metabolites(df)),
        "group_count": int(df[GROUP_COLUMN].nunique()),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_report[
            "duplicate_row_count"
        ],
        "repeated_patients": patient_report[
            "repeated_patient_count"
        ],
        "metabolites_with_missing_values": int(
            metabolite_report["missing_count"].gt(0).sum()
        ),
        "metabolites_with_infinite_values": int(
            metabolite_report["infinite_count"].gt(0).sum()
        ),
        "metabolites_with_zero_values": int(
            metabolite_report["zero_count"].gt(0).sum()
        ),
        "metabolites_with_negative_values": int(
            metabolite_report["negative_count"].gt(0).sum()
        ),
        "constant_metabolites": int(
            metabolite_report["constant_feature"].sum()
        ),
    }

    return {
        "summary": summary,
        "overview": dataset_overview(df),
        "missingness": missingness_report(df),
        "duplicates": duplicate_report,
        "patients": patient_report,
        "groups": group_sample_counts(df),
        "metabolites": metabolite_report,
    }
