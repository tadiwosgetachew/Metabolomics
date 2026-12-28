"""
Principal Component Analysis (PCA) for metabolomics data.

Features:
- No transformation or log2 transformation.
- Standard, Pareto, and no variance scaling.
- Optional mean or median imputation.
- Automatic exclusion of constant metabolites.
- PCA scores, component coefficients, and explained variance.
- Reusable fitted PCA and preprocessing objects.

For predictive modelling, fit preprocessing inside each cross-validation fold.
This module is intended for exploratory PCA on a defined analysis dataset.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class PCAResult:
    """Container for PCA results and fitted preprocessing objects."""

    model: PCA
    scaler: StandardScaler | None
    imputer: SimpleImputer | None
    scores: pd.DataFrame
    loadings: pd.DataFrame
    explained_variance: pd.DataFrame
    transformed_data: pd.DataFrame
    excluded_features: list
    scaling: str
    missing_strategy: str
    transform: str = "none"


def _validate_input(X: pd.DataFrame) -> None:
    """Validate the metabolite abundance matrix."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if X.empty:
        raise ValueError("X must not be empty.")
    if X.index.has_duplicates:
        raise ValueError("X must have a unique sample index.")
    if X.columns.has_duplicates:
        raise ValueError("X must have unique metabolite column names.")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise TypeError("All metabolite columns must be numeric.")
    values = X.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("X contains infinite values.")
    if X.isna().all(axis=0).any():
        raise ValueError("X contains entirely missing metabolite columns.")


def _prepare_data(
    X: pd.DataFrame,
    scaling: str,
    missing_strategy: str,
    transform: str,
):
    """Impute, transform, remove constants, and scale the input matrix."""
    valid_scaling = {"standard", "pareto", "none"}
    valid_missing = {"raise", "mean", "median"}
    valid_transform = {"none", "log2"}

    if scaling not in valid_scaling:
        raise ValueError("scaling must be 'standard', 'pareto', or 'none'.")
    if missing_strategy not in valid_missing:
        raise ValueError("missing_strategy must be 'raise', 'mean', or 'median'.")
    if transform not in valid_transform:
        raise ValueError("transform must be 'none' or 'log2'.")

    data = X.astype(float).copy()
    imputer = None

    if data.isna().any().any():
        if missing_strategy == "raise":
            raise ValueError(
                "X contains missing values. Use missing_strategy='mean' "
                "or 'median' to impute them."
            )
        imputer = SimpleImputer(strategy=missing_strategy)
        data = pd.DataFrame(
            imputer.fit_transform(data),
            index=X.index,
            columns=X.columns,
        )

    # Match the notebook order: impute first, then apply any transformation.
    if transform == "log2":
        if (data <= 0).any().any():
            raise ValueError(
                "Log2 transformation requires strictly positive values "
                "after imputation."
            )
        data = np.log2(data)

    # Constant features do not contribute to PCA.
    variances = data.var(axis=0, ddof=0)
    excluded_features = variances[variances <= 0].index.tolist()
    data = data.drop(columns=excluded_features)

    if data.empty:
        raise ValueError(
            "No variable metabolites remain after removing constant features."
        )

    scaler = None
    if scaling == "standard":
        scaler = StandardScaler()
        transformed = scaler.fit_transform(data)
    elif scaling == "pareto":
        # Pareto divisor = sqrt(sample/population standard deviation).
        # StandardScaler.var_ uses population variance (ddof=0).
        scaler = StandardScaler()
        scaler.fit(data)
        scaler.scale_ = np.sqrt(np.sqrt(scaler.var_))
        transformed = scaler.transform(data)
    else:
        # sklearn PCA centers features internally, but does not scale them.
        transformed = data.to_numpy()

    transformed_data = pd.DataFrame(
        transformed,
        index=data.index,
        columns=data.columns,
    )
    return transformed_data, scaler, imputer, excluded_features


def run_pca(
    X: pd.DataFrame,
    n_components: int = 5,
    scaling: str = "pareto",
    missing_strategy: str = "raise",
    random_state: int = 42,
    transform: str = "none",
) -> PCAResult:
    """
    Fit PCA to a metabolite abundance matrix.

    Parameters
    ----------
    X : pandas.DataFrame
        Rows represent samples; columns represent metabolites.
    n_components : int, default=5
        Number of principal components to calculate.
    scaling : {'standard', 'pareto', 'none'}, default='pareto'
        Variance scaling applied before PCA.
    missing_strategy : {'raise', 'mean', 'median'}, default='raise'
        Missing-value handling. Mean and median imputation are feature-wise.
    random_state : int, default=42
        Random state passed to PCA (relevant to randomized solvers).
    transform : {'none', 'log2'}, default='none'
        Optional abundance transformation applied after imputation and
        before feature filtering and scaling.

    Returns
    -------
    PCAResult
        Fitted model, scores, component coefficients, explained variance,
        transformed data, and preprocessing objects.
    """
    _validate_input(X)

    if (
        not isinstance(n_components, int)
        or isinstance(n_components, bool)
        or n_components < 1
    ):
        raise ValueError("n_components must be a positive integer.")

    transformed_data, scaler, imputer, excluded_features = _prepare_data(
        X=X,
        scaling=scaling,
        missing_strategy=missing_strategy,
        transform=transform,
    )

    max_components = min(transformed_data.shape)
    if n_components > max_components:
        raise ValueError(
            f"n_components={n_components} exceeds the maximum allowed "
            f"value of {max_components}."
        )

    model = PCA(n_components=n_components, random_state=random_state)
    scores_array = model.fit_transform(transformed_data)

    component_names = [f"PC{i + 1}" for i in range(n_components)]
    scores = pd.DataFrame(
        scores_array,
        index=X.index,
        columns=component_names,
    )
    scores.index.name = X.index.name or "sample_id"

    # These are PCA component coefficients/eigenvector coefficients,
    # not correlation loadings.
    loadings = pd.DataFrame(
        model.components_.T,
        index=transformed_data.columns,
        columns=component_names,
    )
    loadings.index.name = "metabolite"

    explained_variance = pd.DataFrame(
        {
            "component": component_names,
            "explained_variance": model.explained_variance_,
            "explained_variance_ratio": model.explained_variance_ratio_,
        }
    )
    explained_variance["cumulative_explained_variance"] = (
        explained_variance["explained_variance_ratio"].cumsum()
    )

    return PCAResult(
        model=model,
        scaler=scaler,
        imputer=imputer,
        scores=scores,
        loadings=loadings,
        explained_variance=explained_variance,
        transformed_data=transformed_data,
        excluded_features=excluded_features,
        scaling=scaling,
        missing_strategy=missing_strategy,
        transform=transform,
    )


def summarize_pca(result: PCAResult) -> pd.DataFrame:
    """Return a concise explained-variance summary."""
    if not isinstance(result, PCAResult):
        raise TypeError("result must be a PCAResult instance.")
    return result.explained_variance.copy()


def get_pca_scores(result: PCAResult) -> pd.DataFrame:
    """Return PCA sample scores."""
    if not isinstance(result, PCAResult):
        raise TypeError("result must be a PCAResult instance.")
    return result.scores.copy()


def get_pca_loadings(result: PCAResult) -> pd.DataFrame:
    """Return metabolite component coefficients."""
    if not isinstance(result, PCAResult):
        raise TypeError("result must be a PCAResult instance.")
    return result.loadings.copy()