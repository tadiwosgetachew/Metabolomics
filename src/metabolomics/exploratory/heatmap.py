
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class HeatmapData:
    """Prepared data and metadata for an interactive heatmap."""

    values: pd.DataFrame
    groups: pd.Series
    selected_metabolites: list
    scaling: str
    transform: str
    selection_method: str


def prepare_heatmap_data(
    X: pd.DataFrame,
    groups: pd.Series,
    metabolites: Optional[Sequence[str]] = None,
    top_n: Optional[int] = None,
    group1: Optional[str] = None,
    group2: Optional[str] = None,
    transform: str = "none",
    scaling: str = "zscore",
) -> HeatmapData:
    """
    Prepare metabolomics data for heatmap visualization.

    Parameters
    ----------
    X : pandas.DataFrame
        Numeric sample-by-metabolite abundance matrix.
    groups : pandas.Series
        Group labels aligned with X.
    metabolites : sequence of str, optional
        Explicit metabolite selection, e.g. significant metabolites.
    top_n : int, optional
        Select the top N most variable metabolites.
        If omitted, all available metabolites are retained.
    group1, group2 : str, optional
        Restrict the heatmap to a pairwise group comparison.
        Both must be provided together.
    transform : {"none", "log2"}
        Optional abundance transformation before scaling.
    scaling : {"zscore", "none"}
        Z-score each metabolite across the selected samples,
        or retain transformed abundance values.

    Returns
    -------
    HeatmapData
        Prepared matrix, aligned group labels, and selection metadata.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")

    if X.empty:
        raise ValueError("X contains no samples or metabolites.")

    if not X.index.is_unique or not groups.index.is_unique:
        raise ValueError("Sample indexes must be unique.")

    if not X.index.equals(groups.index):
        raise ValueError("X and groups must have identical indexes and order.")

    if X.columns.has_duplicates:
        raise ValueError("Metabolite column names must be unique.")

    if groups.isna().any():
        raise ValueError("Group labels contain missing values.")

    if (group1 is None) != (group2 is None):
        raise ValueError("Provide both group1 and group2, or neither.")

    if group1 is not None:
        if group1 == group2:
            raise ValueError("Choose two different groups.")

        available_groups = set(groups.unique())
        missing_groups = {group1, group2} - available_groups

        if missing_groups:
            raise ValueError(
                f"Groups not found in the dataset: {sorted(missing_groups)}"
            )

        mask = groups.isin([group1, group2])
        X = X.loc[mask].copy()
        groups = groups.loc[mask].copy()

    if X.empty:
        raise ValueError("No samples remain after group filtering.")

    if X.shape[0] < 2:
        raise ValueError("At least two samples are required.")

    if X.shape[1] == 0:
        raise ValueError("No metabolite columns are available.")

    non_numeric = X.select_dtypes(exclude="number").columns.tolist()

    if non_numeric:
        raise TypeError(
            f"Non-numeric metabolite columns detected: {non_numeric}"
        )

    values = X.astype(float).copy()

    if values.isna().any().any():
        raise ValueError(
            "Missing metabolite values detected. "
            "Apply preprocessing or imputation before heatmap preparation."
        )

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Metabolite data contains infinite values.")

    # Transform abundance values before feature selection and scaling.
    if transform == "none":
        pass
    elif transform == "log2":
        if (values <= 0).any().any():
            raise ValueError(
                "Log2 transformation requires strictly positive values."
            )
        values = np.log2(values)
    else:
        raise ValueError("transform must be 'none' or 'log2'.")

    # Select metabolites.
    if metabolites is not None and top_n is not None:
        raise ValueError(
            "Use either explicit metabolites or top_n, not both."
        )

    if metabolites is not None:
        selected = list(dict.fromkeys(metabolites))

        if not selected:
            raise ValueError("The metabolite selection is empty.")

        missing = set(selected) - set(values.columns)

        if missing:
            raise ValueError(
                f"Selected metabolites not found: {sorted(missing)}"
            )

        values = values.loc[:, selected]
        selection_method = "explicit"

    elif top_n is not None:
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer.")

        variances = values.var(axis=0, ddof=1)
        selected = (
            variances.sort_values(ascending=False, kind="stable")
            .head(top_n)
            .index.tolist()
        )

        values = values.loc[:, selected]
        selection_method = f"top_{len(selected)}_variable"

    else:
        selected = values.columns.tolist()
        selection_method = "all_metabolites"

    if values.shape[1] < 2:
        raise ValueError(
            "At least two metabolites are required for a clustered heatmap."
        )

    # Scale each metabolite across the selected samples.
    if scaling == "zscore":
        scaled = StandardScaler().fit_transform(values)
        values = pd.DataFrame(
            scaled,
            index=values.index,
            columns=values.columns,
        )
    elif scaling != "none":
        raise ValueError("scaling must be 'zscore' or 'none'.")

    return HeatmapData(
        values=values,
        groups=groups,
        selected_metabolites=selected,
        scaling=scaling,
        transform=transform,
        selection_method=selection_method,
    )
