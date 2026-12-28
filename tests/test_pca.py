import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from metabolomics.exploratory import (
    PCAResult,
    run_pca,
    summarize_pca,
    get_pca_scores,
    get_pca_loadings,
)


@pytest.fixture
def metabolomics_data():
    rng = np.random.default_rng(42)
    data = rng.lognormal(mean=2, sigma=0.5, size=(30, 8))
    return pd.DataFrame(
        data,
        index=[f"sample_{i}" for i in range(30)],
        columns=[f"metabolite_{i}" for i in range(8)],
    )


def test_run_pca_returns_pca_result(metabolomics_data):
    assert isinstance(run_pca(metabolomics_data), PCAResult)


def test_pca_scores_and_loadings_have_expected_shapes(metabolomics_data):
    result = run_pca(metabolomics_data, n_components=3)
    assert result.scores.shape == (30, 3)
    assert list(result.scores.columns) == ["PC1", "PC2", "PC3"]
    assert result.loadings.shape == (8, 3)
    assert list(result.loadings.index) == list(metabolomics_data.columns)


def test_explained_variance_is_valid(metabolomics_data):
    result = run_pca(metabolomics_data, n_components=5)
    variance = result.explained_variance
    assert len(variance) == 5
    assert variance["explained_variance_ratio"].between(0, 1).all()
    assert variance["cumulative_explained_variance"].is_monotonic_increasing
    assert variance["cumulative_explained_variance"].iloc[-1] <= 1.0 + 1e-10


@pytest.mark.parametrize("scaling", ["standard", "pareto", "none"])
def test_pca_supports_scaling_methods(metabolomics_data, scaling):
    result = run_pca(metabolomics_data, scaling=scaling)
    assert result.scaling == scaling
    assert result.scores.shape[0] == 30


def test_pca_standard_scaling(metabolomics_data):
    result = run_pca(metabolomics_data, scaling="standard")
    assert result.scaler is not None
    np.testing.assert_allclose(
        result.transformed_data.mean(axis=0).to_numpy(), 0, atol=1e-10
    )
    np.testing.assert_allclose(
        result.transformed_data.std(axis=0, ddof=0).to_numpy(), 1, atol=1e-10
    )


def test_pca_pareto_scaling(metabolomics_data):
    result = run_pca(metabolomics_data, scaling="pareto")
    expected_scales = np.sqrt(
        np.sqrt(metabolomics_data.var(axis=0, ddof=0).to_numpy())
    )
    np.testing.assert_allclose(result.scaler.scale_, expected_scales)


def test_pca_no_scaling(metabolomics_data):
    result = run_pca(metabolomics_data, scaling="none")
    assert result.scaler is None
    np.testing.assert_allclose(
        result.transformed_data.to_numpy(), metabolomics_data.to_numpy()
    )


def test_pca_rejects_missing_values_by_default(metabolomics_data):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="contains missing values"):
        run_pca(data)


@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_pca_supports_imputation(metabolomics_data, strategy):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = np.nan
    result = run_pca(data, missing_strategy=strategy)
    assert result.imputer is not None
    assert result.imputer.strategy == strategy
    assert not result.transformed_data.isna().any().any()


def test_mean_imputation_matches_column_mean(metabolomics_data):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = np.nan

    # Calculate the mean after introducing the missing value.
    expected_mean = data.iloc[:, 0].mean()

    result = run_pca(
        data,
        scaling="none",
        missing_strategy="mean",
        n_components=2,
    )

    assert result.transformed_data.iloc[0, 0] == pytest.approx(
        expected_mean
    )


def test_log2_transform_is_applied_before_scaling(metabolomics_data):
    result = run_pca(
        metabolomics_data,
        transform="log2",
        scaling="none",
        n_components=2,
    )
    expected = np.log2(metabolomics_data)
    np.testing.assert_allclose(result.transformed_data, expected)
    assert result.transform == "log2"


def test_log2_transform_rejects_zero_or_negative_values(metabolomics_data):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        run_pca(data, transform="log2")


def test_log2_transform_occurs_after_imputation(metabolomics_data):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = np.nan

    # Mean is calculated from the non-missing observations.
    expected_mean = data.iloc[:, 0].mean()

    result = run_pca(
        data,
        transform="log2",
        scaling="none",
        missing_strategy="mean",
        n_components=2,
    )

    assert result.transformed_data.iloc[0, 0] == pytest.approx(
        np.log2(expected_mean)
    )
def test_log2_transform_occurs_after_imputation(metabolomics_data):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = np.nan

    # Mean is calculated from the non-missing observations.
    expected_mean = data.iloc[:, 0].mean()

    result = run_pca(
        data,
        transform="log2",
        scaling="none",
        missing_strategy="mean",
        n_components=2,
    )

    assert result.transformed_data.iloc[0, 0] == pytest.approx(
        np.log2(expected_mean)
    )

    assert result.transformed_data.iloc[0, 0] == pytest.approx(
        np.log2(expected_mean)
    )


def test_original_notebook_workflow_is_reproduced(metabolomics_data):
    """Match mean-imputation -> numeric feature matrix -> StandardScaler -> PCA."""
    data = metabolomics_data.copy()
    data.iloc[2, 1] = np.nan

    expected_imputed = SimpleImputer(strategy="mean").fit_transform(data)
    expected_scaled = StandardScaler().fit_transform(expected_imputed)
    expected_pca = PCA(n_components=2).fit(expected_scaled)

    result = run_pca(
        data,
        n_components=2,
        transform="none",
        scaling="standard",
        missing_strategy="mean",
    )

    np.testing.assert_allclose(
        result.explained_variance["explained_variance_ratio"],
        expected_pca.explained_variance_ratio_,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.transformed_data.to_numpy(), expected_scaled, atol=1e-10
    )


def test_pca_excludes_constant_features(metabolomics_data):
    data = metabolomics_data.copy()
    data["constant_metabolite"] = 5.0
    result = run_pca(data)
    assert "constant_metabolite" in result.excluded_features
    assert "constant_metabolite" not in result.loadings.index


def test_pca_rejects_entirely_missing_features(metabolomics_data):
    data = metabolomics_data.copy()
    data["all_missing"] = np.nan
    with pytest.raises(ValueError, match="entirely missing"):
        run_pca(data, missing_strategy="mean")


def test_pca_rejects_invalid_scaling(metabolomics_data):
    with pytest.raises(ValueError, match="scaling"):
        run_pca(metabolomics_data, scaling="invalid")


def test_pca_rejects_invalid_missing_strategy(metabolomics_data):
    with pytest.raises(ValueError, match="missing_strategy"):
        run_pca(metabolomics_data, missing_strategy="invalid")


def test_pca_rejects_invalid_transform(metabolomics_data):
    with pytest.raises(ValueError, match="transform"):
        run_pca(metabolomics_data, transform="log10")


def test_pca_rejects_invalid_component_count(metabolomics_data):
    with pytest.raises(ValueError):
        run_pca(metabolomics_data, n_components=0)
    with pytest.raises(ValueError, match="maximum allowed"):
        run_pca(metabolomics_data, n_components=100)


def test_pca_rejects_duplicate_sample_indices(metabolomics_data):
    data = metabolomics_data.copy()
    data.index = ["sample"] * len(data)
    with pytest.raises(ValueError, match="unique sample index"):
        run_pca(data)


def test_pca_rejects_infinite_values(metabolomics_data):
    data = metabolomics_data.copy()
    data.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        run_pca(data)


def test_pca_rejects_non_numeric_values(metabolomics_data):
    data = metabolomics_data.copy()
    data["bad"] = "not numeric"
    with pytest.raises(TypeError, match="numeric"):
        run_pca(data)


def test_pca_summary_and_accessors_return_copies(metabolomics_data):
    result = run_pca(metabolomics_data)
    assert summarize_pca(result).equals(result.explained_variance)
    assert get_pca_scores(result).equals(result.scores)
    assert get_pca_loadings(result).equals(result.loadings)
    assert get_pca_scores(result) is not result.scores
    assert get_pca_loadings(result) is not result.loadings
