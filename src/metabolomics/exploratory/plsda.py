
"""Exploratory Partial Least Squares Discriminant Analysis (PLS-DA)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class PLSDAResult:
    """Container for fitted PLS-DA results."""

    model: PLSRegression
    imputer: SimpleImputer
    scaler: StandardScaler
    scores: pd.DataFrame
    loadings: pd.DataFrame
    vip_scores: pd.Series
    explained_variance: dict
    class_labels: list
    feature_names: list
    transformed_data: pd.DataFrame


def _validate_inputs(X, groups):
    """Validate metabolite data and group labels."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")

    if X.empty:
        raise ValueError("X cannot be empty.")

    if not X.index.is_unique:
        raise ValueError("X must have a unique sample index.")

    if not X.columns.is_unique:
        raise ValueError("X must have unique feature names.")

    if not groups.index.is_unique:
        raise ValueError("groups must have a unique sample index.")

    if not X.index.equals(groups.index):
        raise ValueError("X and groups must have identical sample indices.")

    if groups.isna().any():
        raise ValueError("Group labels cannot contain missing values.")

    if groups.astype(str).str.strip().eq("").any():
        raise ValueError("Group labels cannot be blank.")

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All metabolite features must be numeric.")

    values = X.to_numpy(dtype=float)

    if np.isinf(values).any():
        raise ValueError("X contains infinite values.")

    if np.isnan(values).all(axis=0).any():
        raise ValueError("A feature contains only missing values.")

    if groups.nunique() < 2:
        raise ValueError("PLS-DA requires at least two groups.")

    return values



def calculate_vip(model):
    """
    Calculate Variable Importance in Projection (VIP) scores.

    Uses component-wise explained response variation and
    normalized X-weight vectors.

    The mean squared VIP across features should equal 1,
    subject to numerical precision.
    """

    T = np.asarray(model.x_scores_, dtype=float)
    W = np.asarray(model.x_weights_, dtype=float)
    Q = np.asarray(model.y_loadings_, dtype=float)

    if T.ndim != 2 or W.ndim != 2 or Q.ndim != 2:
        raise ValueError("PLS model components must be two-dimensional.")

    p, h = W.shape

    if T.shape[1] != h or Q.shape[1] != h:
        raise ValueError("Inconsistent number of PLS components.")

    # Normalize each component's X-weight vector.
    weight_norms = np.linalg.norm(W, axis=0)

    if np.any(weight_norms <= 0):
        raise ValueError("Cannot calculate VIP with zero X-weight vectors.")

    W_normalized = W / weight_norms

    # Component-wise explained response variation.
    t_ss = np.sum(T ** 2, axis=0)
    q_ss = np.sum(Q ** 2, axis=0)
    explained_response = t_ss * q_ss

    total_explained = explained_response.sum()

    if not np.isfinite(total_explained) or total_explained <= 0:
        raise ValueError(
            "Cannot calculate VIP: model has no explained response variation."
        )

    # Weighted contribution of each feature across components.
    vip_squared = (
        p
        * (W_normalized ** 2 @ explained_response)
        / total_explained
    )

    vip = np.sqrt(np.maximum(vip_squared, 0.0))

    return pd.Series(
        vip,
        index=model.feature_names_in_,
        name="VIP",
    )



def run_plsda(
    X,
    groups,
    n_components=2,
    scaling="standard",
    missing_strategy="mean",
):
    """Fit an exploratory multiclass PLS-DA model."""

    _validate_inputs(X, groups)

    if not isinstance(n_components, int) or n_components < 1:
        raise ValueError("n_components must be a positive integer.")

    if scaling not in {"standard", "none"}:
        raise ValueError("scaling must be 'standard' or 'none'.")

    if missing_strategy not in {"mean", "median", "raise"}:
        raise ValueError(
            "missing_strategy must be 'mean', 'median', or 'raise'."
        )

    if missing_strategy == "raise" and X.isna().any().any():
        raise ValueError("X contains missing values.")

    classes = sorted(groups.unique().tolist(), key=str)

    # One-hot response matrix: avoids treating class labels as continuous.
    Y = pd.get_dummies(groups).reindex(
        columns=classes, fill_value=0
    ).astype(float)

    max_components = min(
        n_components,
        X.shape[1],
        X.shape[0] - 1,
    )

    if max_components < 1:
        raise ValueError("Not enough samples or features for PLS-DA.")

    imputer = SimpleImputer(
        strategy="mean" if missing_strategy == "raise" else missing_strategy
    )

    X_imputed = imputer.fit_transform(X)

    feature_names = X.columns.tolist()

    if scaling == "standard":
        scaler = StandardScaler()
        X_processed = scaler.fit_transform(X_imputed)
    else:
        scaler = None
        X_processed = X_imputed

    transformed = pd.DataFrame(
        X_processed,
        index=X.index,
        columns=feature_names,
    )

    model = PLSRegression(
        n_components=max_components,
        scale=False,
    )

    model.fit(transformed, Y)

    scores = pd.DataFrame(
        model.x_scores_,
        index=X.index,
        columns=[
            f"PLS{i + 1}"
            for i in range(max_components)
        ],
    )

    loadings = pd.DataFrame(
        model.x_loadings_,
        index=feature_names,
        columns=[
            f"PLS{i + 1}"
            for i in range(max_components)
        ],
    )

    vip = calculate_vip(model)

    explained_variance = {
        "x": np.asarray(model.x_rotations_),
        "y": np.asarray(model.y_loadings_),
        "n_components": max_components,
    }

    return PLSDAResult(
        model=model,
        imputer=imputer,
        scaler=scaler,
        scores=scores,
        loadings=loadings,
        vip_scores=vip.sort_values(ascending=False),
        explained_variance=explained_variance,
        class_labels=classes,
        feature_names=feature_names,
        transformed_data=transformed,
    )


def get_plsda_scores(result):
    """Return sample scores."""

    if not isinstance(result, PLSDAResult):
        raise TypeError("result must be a PLSDAResult.")

    return result.scores.copy()


def get_plsda_loadings(result):
    """Return metabolite loadings."""

    if not isinstance(result, PLSDAResult):
        raise TypeError("result must be a PLSDAResult.")

    return result.loadings.copy()


def summarize_plsda(result):
    """Return a concise model summary."""

    if not isinstance(result, PLSDAResult):
        raise TypeError("result must be a PLSDAResult.")

    return {
        "samples": result.scores.shape[0],
        "metabolites": len(result.feature_names),
        "groups": result.class_labels,
        "n_components": result.scores.shape[1],
        "top_metabolites": result.vip_scores.head(10),
    }
