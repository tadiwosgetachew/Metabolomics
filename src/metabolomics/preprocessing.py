
"""Preprocessing functions for metabolomics abundance data."""

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def _validate_numeric_dataframe(X, allow_missing=True):
    """Validate a numeric DataFrame without modifying it."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("X must not be empty.")

    if not X.columns.is_unique:
        raise ValueError("X contains duplicate feature names.")

    non_numeric = [
        col for col in X.columns
        if not pd.api.types.is_numeric_dtype(X[col])
    ]

    if non_numeric:
        raise TypeError(
            f"Non-numeric features detected: {non_numeric}"
        )

    values = X.to_numpy(dtype=float)

    if np.isinf(values).any():
        raise ValueError("X contains infinite values.")

    if not allow_missing and np.isnan(values).any():
        raise ValueError("X contains missing values.")

    return X


def log_transform(X, method="log2"):
    """
    Apply a logarithmic transformation to positive abundances.

    Missing values are preserved for subsequent imputation.
    Zero and negative observed values are rejected.
    """

    _validate_numeric_dataframe(X, allow_missing=True)

    if method == "none":
        return X.copy()

    if method not in ("log2", "log10"):
        raise ValueError(
            f"Unknown log method: {method}. "
            "Choose 'log2', 'log10', or 'none'."
        )

    observed = X.to_numpy(dtype=float)
    observed = observed[~np.isnan(observed)]

    if (observed <= 0).any():
        raise ValueError(
            "Log transformation requires positive values. "
            "Investigate zeros and negative values first."
        )

    if method == "log2":
        return np.log2(X)

    return np.log10(X)


def impute_missing_values(X, strategy="median"):
    """
    Impute missing values in a numeric feature matrix.

    Imputation is performed independently for each feature.
    Features containing only missing values are rejected because
    their median or mean cannot be estimated from observations.
    """

    _validate_numeric_dataframe(X, allow_missing=True)

    valid_strategies = (
        "mean",
        "median",
        "most_frequent",
        "constant",
    )

    if strategy not in valid_strategies:
        raise ValueError(
            f"Unknown imputation strategy: {strategy}. "
            f"Choose from {valid_strategies}."
        )

    all_missing = X.columns[X.isna().all()].tolist()

    if all_missing:
        raise ValueError(
            "Features contain only missing values: "
            f"{all_missing}"
        )

    if not X.isna().any().any():
        return X.copy()

    imputer = SimpleImputer(strategy=strategy)

    transformed = imputer.fit_transform(X)

    return pd.DataFrame(
        transformed,
        index=X.index,
        columns=X.columns,
    )


def scale_data(X, method="standard"):
    """
    Scale metabolomics features.

    Methods
    -------
    standard:
        Mean-centering and division by population standard deviation.
    pareto:
        Mean-centering and division by the square root of standard
        deviation.
    none:
        Return an unchanged copy.

    Constant features are retained as zeros after centering.
    """

    _validate_numeric_dataframe(X, allow_missing=False)

    if method == "none":
        return X.copy()

    if method == "standard":
        scaler = StandardScaler()

        scaled = scaler.fit_transform(X)

    elif method == "pareto":
        centered = X - X.mean(axis=0)

        std = centered.std(axis=0, ddof=0)

        # A constant feature has centered values equal to zero.
        # Replacing its zero SD with one avoids division by zero.
        safe_std = std.replace(0, 1)

        scaled = centered.div(
            np.sqrt(safe_std),
            axis=1,
        )

        return scaled

    else:
        raise ValueError(
            f"Unknown scaling method: {method}. "
            "Choose 'standard', 'pareto', or 'none'."
        )

    return pd.DataFrame(
        scaled,
        index=X.index,
        columns=X.columns,
    )


def preprocess_data(
    X,
    log_method="log2",
    imputation="median",
    scaling="standard",
):
    """
    Apply log transformation, imputation, and scaling.

    Important
    ---------
    Imputation is performed in log-transformed space when a
    logarithmic transformation is selected.

    This function fits imputation and scaling parameters on
    all rows supplied. For predictive modelling, use
    fold-specific scikit-learn pipelines instead to prevent
    data leakage.
    """

    X = log_transform(
        X,
        method=log_method,
    )

    X = impute_missing_values(
        X,
        strategy=imputation,
    )

    X = scale_data(
        X,
        method=scaling,
    )

    return X
