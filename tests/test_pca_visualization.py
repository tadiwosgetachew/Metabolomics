
import numpy as np
import pandas as pd
import pytest

from metabolomics.visualization.pca import (
    plot_pca_scores,
    plot_pca_scree,
    plot_pca_loadings,
    plot_pca_biplot,
    save_pca_figures,
)


@pytest.fixture
def pca_data():
    """Small synthetic PCA results for visualization tests."""
    scores = pd.DataFrame(
        {
            "PC1": [-2.0, -1.0, 1.0, 2.0, 0.5, -0.5],
            "PC2": [1.0, 2.0, -1.0, -2.0, 0.5, -0.5],
        },
        index=["S1", "S2", "S3", "S4", "S5", "S6"],
    )

    groups = pd.Series(
        ["C", "C", "H", "H", "P", "P"],
        index=scores.index,
    )

    explained_variance = pd.DataFrame(
        {
            "component": ["PC1", "PC2", "PC3"],
            "explained_variance_ratio": [0.40, 0.25, 0.15],
            "cumulative_explained_variance": [0.40, 0.65, 0.80],
        }
    )

    loadings = pd.DataFrame(
        {
            "PC1": [0.8, -0.7, 0.2, 0.1, np.nan],
            "PC2": [0.3, 0.6, -0.9, 0.1, 0.5],
        },
        index=[
            "Metabolite_A",
            "Metabolite_B",
            "Metabolite_C",
            "Metabolite_D",
            "Metabolite_E",
        ],
    )

    return scores, groups, explained_variance, loadings


# ------------------------------------------------------------------
# PCA scores plot
# ------------------------------------------------------------------

def test_plot_pca_scores_returns_plotly_figure(pca_data):
    scores, groups, variance, _ = pca_data

    fig = plot_pca_scores(scores, groups, variance)

    assert fig is not None
    assert len(fig.data) == 3
    assert fig.layout.title.text == "PCA scores plot"
    assert "PC1 (40.00% variance)" in fig.layout.xaxis.title.text
    assert "PC2 (25.00% variance)" in fig.layout.yaxis.title.text


def test_plot_pca_scores_rejects_missing_components(pca_data):
    _, groups, variance, _ = pca_data

    invalid_scores = pd.DataFrame(
        {"PC1": [1.0, 2.0]},
        index=["S1", "S2"],
    )

    with pytest.raises(ValueError, match="PC1 and PC2"):
        plot_pca_scores(invalid_scores, groups.iloc[:2], variance)


def test_plot_pca_scores_rejects_unmatched_groups(pca_data):
    scores, groups, variance, _ = pca_data

    incomplete_groups = groups.drop("S1")

    with pytest.raises(ValueError, match="no corresponding group"):
        plot_pca_scores(scores, incomplete_groups, variance)


def test_plot_pca_scores_rejects_nonfinite_values(pca_data):
    scores, groups, variance, _ = pca_data

    invalid_scores = scores.copy()
    invalid_scores.loc["S1", "PC1"] = np.inf

    with pytest.raises(ValueError, match="finite values"):
        plot_pca_scores(invalid_scores, groups, variance)


# ------------------------------------------------------------------
# PCA scree plot
# ------------------------------------------------------------------

def test_plot_pca_scree_returns_two_traces(pca_data):
    _, _, variance, _ = pca_data

    fig = plot_pca_scree(variance)

    assert len(fig.data) == 2
    assert fig.data[0].name == "Individual variance"
    assert fig.data[1].name == "Cumulative variance"
    assert fig.layout.title.text == "PCA explained variance"


def test_plot_pca_scree_rejects_missing_columns():
    invalid_variance = pd.DataFrame(
        {"component": ["PC1"], "explained_variance_ratio": [0.4]}
    )

    with pytest.raises(ValueError, match="Explained variance"):
        plot_pca_scree(invalid_variance)


# ------------------------------------------------------------------
# PCA loading plot
# ------------------------------------------------------------------

def test_plot_pca_loadings_selects_top_n(pca_data):
    _, _, _, loadings = pca_data

    fig = plot_pca_loadings(loadings, top_n=2)

    assert len(fig.data) == 1
    assert len(fig.data[0].x) == 2
    assert len(fig.data[0].y) == 2


def test_plot_pca_loadings_rejects_invalid_top_n(pca_data):
    _, _, _, loadings = pca_data

    with pytest.raises(ValueError, match="top_n"):
        plot_pca_loadings(loadings, top_n=0)


def test_plot_pca_loadings_rejects_missing_components():
    invalid_loadings = pd.DataFrame({"PC1": [0.2, 0.3]})

    with pytest.raises(ValueError, match="PC1 and PC2"):
        plot_pca_loadings(invalid_loadings)


# ------------------------------------------------------------------
# PCA biplot
# ------------------------------------------------------------------

def test_plot_pca_biplot_contains_loading_vectors(pca_data):
    scores, groups, variance, loadings = pca_data

    fig = plot_pca_biplot(
        scores,
        loadings,
        groups,
        variance,
        top_n=2,
    )

    # Two loading vectors should be represented by annotations.
    assert len(fig.layout.annotations) == 2

    # The loading endpoints should be available as a separate trace.
    loading_trace = [
        trace for trace in fig.data
        if trace.name == "Metabolite loadings"
    ]

    assert len(loading_trace) == 1
    assert len(loading_trace[0].x) == 2


# ------------------------------------------------------------------
# Saving PCA figures
# ------------------------------------------------------------------

def test_save_pca_figures_creates_four_html_files(
    pca_data, tmp_path
):
    scores, groups, variance, loadings = pca_data

    saved_files = save_pca_figures(
        scores=scores,
        loadings=loadings,
        explained_variance=variance,
        groups=groups,
        output_dir=tmp_path,
        prefix="test_pca",
    )

    assert len(saved_files) == 4

    expected_names = {
        "scores.html",
        "scree.html",
        "loadings.html",
        "biplot.html",
    }

    assert {path.name for path in saved_files} == expected_names

    for path in saved_files:
        assert path.exists()
        assert path.stat().st_size > 0
        assert "<html" in path.read_text(
            encoding="utf-8"
        ).lower()
