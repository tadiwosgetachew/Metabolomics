
"""Patient and sample identity checks for metabolomics datasets."""

from __future__ import annotations

import pandas as pd

from metabolomics.data import (
    CLINICAL_COLUMNS,
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    identify_metabolites,
)


def sample_structure_summary(df: pd.DataFrame) -> dict:
    """Return high-level counts for patient and sample structure."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("df must not be empty.")

    if PATIENT_ID_COLUMN not in df.columns:
        raise ValueError(f"Missing column: {PATIENT_ID_COLUMN}")

    patient_ids = df[PATIENT_ID_COLUMN].dropna()
    counts = patient_ids.value_counts()
    repeated = counts[counts > 1]

    return {
        "total_records": len(df),
        "records_with_patient_id": len(patient_ids),
        "records_without_patient_id": int(
            df[PATIENT_ID_COLUMN].isna().sum()
        ),
        "unique_patients": int(patient_ids.nunique()),
        "repeated_patients": int(len(repeated)),
        "records_beyond_one_per_patient": int(
            (repeated - 1).sum()
        ),
    }


def sample_structure_report(df: pd.DataFrame) -> pd.DataFrame:
    """Report repeated patients, metabolite profiles and metadata conflicts."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("df must not be empty.")

    if PATIENT_ID_COLUMN not in df.columns:
        raise ValueError(f"Missing column: {PATIENT_ID_COLUMN}")

    metabolite_columns = identify_metabolites(df)

    if not metabolite_columns:
        raise ValueError("No metabolite columns identified.")

    metadata_columns = [
        col for col in [GROUP_COLUMN, *CLINICAL_COLUMNS]
        if col in df.columns and col != PATIENT_ID_COLUMN
    ]

    results = []

    identified = df[df[PATIENT_ID_COLUMN].notna()]

    for patient_id, patient_df in identified.groupby(
        PATIENT_ID_COLUMN, sort=False
    ):
        if len(patient_df) < 2:
            continue

        n_profiles = patient_df[metabolite_columns].drop_duplicates().shape[0]

        conflicts = [
            col for col in metadata_columns
            if patient_df[col].nunique(dropna=False) > 1
        ]

        results.append({
            "patient_id": patient_id,
            "n_records": len(patient_df),
            "n_unique_metabolite_profiles": n_profiles,
            "n_duplicate_metabolite_profiles": len(patient_df) - n_profiles,
            "all_metabolite_profiles_identical": n_profiles == 1,
            "conflicting_metadata": conflicts,
        })

    return pd.DataFrame(results)


def deduplicate_by_patient(
    df: pd.DataFrame,
    keep: str = "first",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Retain one row per patient and produce an exclusion audit.

    This function does not modify the original DataFrame.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("df must not be empty.")

    if keep not in {"first", "last"}:
        raise ValueError("keep must be 'first' or 'last'.")

    if PATIENT_ID_COLUMN not in df.columns:
        raise ValueError(f"Missing column: {PATIENT_ID_COLUMN}")

    if df[PATIENT_ID_COLUMN].isna().any():
        raise ValueError(
            "Missing patient IDs must be resolved before deduplication."
        )

    metabolite_columns = identify_metabolites(df)

    if not metabolite_columns:
        raise ValueError("No metabolite columns identified.")

    metadata_columns = [
        col for col in [GROUP_COLUMN, *CLINICAL_COLUMNS]
        if col in df.columns and col != PATIENT_ID_COLUMN
    ]

    working = df.copy()
    working["_source_row_index"] = list(df.index)

    retained = working.drop_duplicates(
        subset=[PATIENT_ID_COLUMN],
        keep=keep,
    )

    audit_records = []

    for patient_id, patient_df in working.groupby(
        PATIENT_ID_COLUMN, sort=False
    ):
        if len(patient_df) < 2:
            continue

        retained_row = retained.loc[
            retained[PATIENT_ID_COLUMN] == patient_id
        ].iloc[0]

        conflicts = [
            col for col in metadata_columns
            if patient_df[col].nunique(dropna=False) > 1
        ]

        for _, excluded_row in patient_df.iterrows():

            if excluded_row["_source_row_index"] == retained_row[
                "_source_row_index"
            ]:
                continue

            retained_profile = retained_row[metabolite_columns]
            excluded_profile = excluded_row[metabolite_columns]

            profiles_identical = retained_profile.equals(excluded_profile)

            audit_records.append({
                "patient_id": patient_id,
                "retained_source_row": retained_row["_source_row_index"],
                "excluded_source_row": excluded_row["_source_row_index"],
                "metabolite_profiles_identical": profiles_identical,
                "conflicting_metadata": conflicts,
                "retention_rule": keep,
            })

    deduplicated = retained.drop(
        columns=["_source_row_index"]
    ).reset_index(drop=True)

    audit = pd.DataFrame(audit_records)

    return deduplicated, audit
