
"""Dataset construction and validation for metabolomics machine learning.

This module creates aligned binary comparison datasets without fitting any
preprocessing or feature-selection operations. All learned transformations
must be fitted later within training folds.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from metabolomics.data import GROUP_COLUMN, PATIENT_ID_COLUMN


ComparisonName = Literal["C_vs_H", "C_vs_P"]

VALID_COMPARISONS = {
    "C_vs_H": ("C", "H"),
    "C_vs_P": ("C", "P"),
}


@dataclass(frozen=True)
class ComparisonDataset:
    """Aligned metabolite data for one binary group comparison.

    Attributes
    ----------
    X:
        Metabolite abundance matrix. Rows are samples and columns are
        metabolite features.
    y:
        Binary labels: positive_group=1, negative_group=0.
    patient_ids:
        Patient identifier for every sample.
    comparison:
        Comparison name, such as ``C_vs_H``.
    positive_group:
        Original positive group label.
    negative_group:
        Original negative group label.
    """

    X: pd.DataFrame
    y: pd.Series
    patient_ids: pd.Series
    comparison: ComparisonName
    positive_group: str
    negative_group: str

    def __post_init__(self):
        """Validate alignment and binary labels after construction."""
        if not isinstance(self.X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not isinstance(self.y, pd.Series):
            raise TypeError("y must be a pandas Series.")

        if not isinstance(self.patient_ids, pd.Series):
            raise TypeError("patient_ids must be a pandas Series.")

        if not self.X.index.is_unique:
            raise ValueError("X sample index must be unique.")

        if not self.X.columns.is_unique:
            raise ValueError("X feature names must be unique.")

        if not self.X.index.equals(self.y.index):
            raise ValueError("X and y indexes must match exactly.")

        if not self.X.index.equals(self.patient_ids.index):
            raise ValueError(
                "X and patient_ids indexes must match exactly."
            )

        if self.X.empty:
            raise ValueError("X must contain samples and features.")

        if self.y.isna().any():
            raise ValueError("Class labels cannot be missing.")

        if self.patient_ids.isna().any():
            raise ValueError("Patient IDs cannot be missing.")

        if self.patient_ids.astype(str).str.strip().eq("").any():
            raise ValueError("Patient IDs cannot be blank.")

        if not self.y.isin([0, 1]).all():
            raise ValueError("Binary labels must contain only 0 and 1.")

        if self.y.nunique() != 2:
            raise ValueError(
                "Both classes must be represented in the dataset."
            )

        values = self.X.to_numpy(dtype=float)

        if np.isinf(values).any():
            raise ValueError("X contains infinite values.")

        if self.X.isna().all().any():
            raise ValueError("X contains an entirely missing feature.")

        if (self.X < 0).any().any():
            raise ValueError("Metabolite abundances cannot be negative.")

    @property
    def n_samples(self) -> int:
        """Number of samples."""
        return len(self.X)

    @property
    def n_features(self) -> int:
        """Number of metabolite features."""
        return self.X.shape[1]

    @property
    def n_patients(self) -> int:
        """Number of distinct patients."""
        return self.patient_ids.nunique()

    @property
    def class_counts(self) -> dict:
        """Sample counts for the two encoded classes."""
        return self.y.value_counts().sort_index().to_dict()

    @property
    def patient_counts(self) -> dict:
        """Distinct patient counts for the two encoded classes."""
        frame = pd.DataFrame(
            {
                "patient_id": self.patient_ids,
                "label": self.y,
            }
        ).drop_duplicates("patient_id")

        return frame["label"].value_counts().sort_index().to_dict()


def prepare_comparison_dataset(
    X: pd.DataFrame,
    metadata: pd.DataFrame,
    comparison: ComparisonName,
    group_column: str = GROUP_COLUMN,
    patient_id_column: str = PATIENT_ID_COLUMN,
) -> ComparisonDataset:
    """Prepare a binary metabolomics dataset for a group comparison.

    CRC is always encoded as the positive class (1). The comparator is
    encoded as the negative class (0).

    No imputation, scaling, transformation, or feature selection is
    performed here.

    Parameters
    ----------
    X:
        Metabolite abundance DataFrame.
    metadata:
        Sample metadata aligned to X.
    comparison:
        Either ``C_vs_H`` or ``C_vs_P``.
    group_column:
        Metadata column containing original group labels.
    patient_id_column:
        Metadata column containing patient identifiers.

    Returns
    -------
    ComparisonDataset
        Validated binary dataset with aligned sample and patient identifiers.
    """
    if comparison not in VALID_COMPARISONS:
        raise ValueError(
            f"Unsupported comparison {comparison!r}. "
            f"Choose from {list(VALID_COMPARISONS)}."
        )

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("X must not be empty.")

    if not X.index.is_unique:
        raise ValueError("X sample index must be unique.")

    if not X.columns.is_unique:
        raise ValueError("X feature names must be unique.")

    if not metadata.index.is_unique:
        raise ValueError("Metadata sample index must be unique.")

    if not X.index.equals(metadata.index):
        raise ValueError(
            "X and metadata must have identical sample indexes "
            "in the same order."
        )

    required_columns = [group_column, patient_id_column]
    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required metadata columns are missing: {missing_columns}"
        )

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in X.dtypes
    ):
        non_numeric = X.columns[
            ~X.dtypes.map(pd.api.types.is_numeric_dtype)
        ].tolist()

        raise ValueError(
            f"Non-numeric metabolite features detected: {non_numeric}"
        )

    values = X.to_numpy(dtype=float)

    if np.isinf(values).any():
        raise ValueError("X contains infinite values.")

    if (X < 0).any().any():
        raise ValueError("Metabolite abundances cannot be negative.")

    if X.isna().all().any():
        all_missing = X.columns[X.isna().all()].tolist()
        raise ValueError(
            f"Entirely missing metabolite features: {all_missing}"
        )

    groups = metadata[group_column]

    if groups.isna().any():
        raise ValueError("Group labels cannot be missing.")

    if groups.astype(str).str.strip().eq("").any():
        raise ValueError("Group labels cannot be blank.")

    patient_ids = metadata[patient_id_column]

    if patient_ids.isna().any():
        raise ValueError("Patient IDs cannot be missing.")

    if patient_ids.astype(str).str.strip().eq("").any():
        raise ValueError("Patient IDs cannot be blank.")

    positive_group, negative_group = VALID_COMPARISONS[comparison]

    selected_mask = groups.isin(
        [positive_group, negative_group]
    )

    if not selected_mask.any():
        raise ValueError(
            f"No samples found for comparison {comparison}."
        )

    selected_groups = groups.loc[selected_mask]

    observed_groups = set(selected_groups.unique())
    expected_groups = {positive_group, negative_group}

    if observed_groups != expected_groups:
        raise ValueError(
            f"Comparison {comparison} requires both groups "
            f"{sorted(expected_groups)}. Found: "
            f"{sorted(observed_groups)}."
        )

    selected_index = X.index[selected_mask.to_numpy()]

    X_comparison = X.loc[selected_index].copy()

    selected_original_groups = groups.loc[selected_index]

    y = selected_original_groups.map(
        {
            positive_group: 1,
            negative_group: 0,
        }
    ).astype("int8")

    y.name = "class_label"

    patient_series = patient_ids.loc[selected_index].copy()
    patient_series.name = "patient_id"

    return ComparisonDataset(
        X=X_comparison,
        y=y,
        patient_ids=patient_series,
        comparison=comparison,
        positive_group=positive_group,
        negative_group=negative_group,
    )



def prepare_comparison_from_loaded_data(
    data: dict,
    comparison: ComparisonName,
) -> ComparisonDataset:
    """Prepare a comparison directly from load_metabolomics_data output."""
    if not isinstance(data, dict):
        raise TypeError("data must be the dictionary returned by the loader.")

    required_keys = {"X", "metadata"}
    missing_keys = required_keys.difference(data)

    if missing_keys:
        raise ValueError(
            f"Loaded data is missing required keys: {sorted(missing_keys)}"
        )

    return prepare_comparison_dataset(
        X=data["X"],
        metadata=data["metadata"],
        comparison=comparison,
    )
