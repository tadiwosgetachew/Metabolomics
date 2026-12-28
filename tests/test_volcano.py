
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from metabolomics.visualization.volcano import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    plot_volcano,
)


@pytest.fixture
def volcano_results():
    """Create synthetic differential-analysis results."""

    return pd.DataFrame({
        "metabolite": [
            "Strong_Up",
            "Modest_Up",
            "Strong_Down",
            "Modest_Down",
            "Zero_Effect",
            "Not_Significant",
        ],
        "pvalue": [
            0.0001,
            0.001,
            0.0002,
            0.002,
            0.0005,
            0.20,
        ],
        "pvalue_adj": [
            0.001,
            0.01,
            0.002,
            0.02,
            0.03,
            0.20,
        ],
        "log2_fold_change": [
            1.5,
            0.5,
            -1.5,
            -0.5,
            0.0,
            1.2,
        ],
        "mean_group1": [
            20, 15, 5, 8, 10, 25,
        ],
        "mean_group2": [
            5, 10, 20, 12, 10, 10,
        ],
        "group1": ["C"] * 6,
        "group2": ["H"] * 6,
    })


def test_plot_volcano_returns_plotly_figure(volcano_results):
    fig = plot_volcano(volcano_results)

    assert isinstance(fig, go.Figure)


def test_volcano_plot_has_six_categories(volcano_results):
    fig = plot_volcano(volcano_results)

    trace_categories = {
        trace.name for trace in fig.data
    }

    expected_categories = set(CATEGORY_ORDER)

    assert trace_categories == expected_categories


def test_volcano_plot_classifies_metabolites_correctly(
    volcano_results,
):
    fig = plot_volcano(volcano_results)

    observed = {}

    for trace in fig.data:
        for metabolite in trace.text:
            observed[metabolite] = trace.name

    expected = {
        "Strong_Up": "Strongly upregulated",
        "Modest_Up": "Modestly upregulated",
        "Strong_Down": "Strongly downregulated",
        "Modest_Down": "Modestly downregulated",
        "Zero_Effect": "FDR significant, zero effect",
        "Not_Significant": "Not significant",
    }

    assert observed == expected


def test_volcano_plot_uses_correct_colors(volcano_results):
    fig = plot_volcano(volcano_results)

    observed_colors = {
        trace.name: trace.marker.color
        for trace in fig.data
    }

    for category in CATEGORY_ORDER:
        assert observed_colors[category] == CATEGORY_COLORS[category]


def test_volcano_plot_has_no_visible_text_annotations(
    volcano_results,
):
    fig = plot_volcano(volcano_results)

    for trace in fig.data:
        assert trace.mode == "markers"


def test_volcano_plot_shows_metabolite_names_on_hover(
    volcano_results,
):
    fig = plot_volcano(volcano_results)

    for trace in fig.data:
        assert trace.text is not None
        assert trace.hovertemplate is not None

        assert "<b>%{text}</b>" in trace.hovertemplate


def test_volcano_plot_contains_fdr_threshold(
    volcano_results,
):
    fig = plot_volcano(
        volcano_results,
        alpha=0.05,
    )

    horizontal_lines = [
        shape for shape in fig.layout.shapes
        if shape.type == "line"
        and shape.y0 == shape.y1
    ]

    assert len(horizontal_lines) == 1

    assert horizontal_lines[0].y0 == pytest.approx(
        -np.log10(0.05)
    )


def test_volcano_plot_contains_fold_change_thresholds(
    volcano_results,
):
    fig = plot_volcano(
        volcano_results,
        fold_change_threshold=1.0,
    )

    vertical_lines = [
        shape for shape in fig.layout.shapes
        if shape.type == "line"
        and shape.x0 == shape.x1
    ]

    assert len(vertical_lines) == 2

    observed_positions = {
        shape.x0 for shape in vertical_lines
    }

    assert observed_positions == {-1.0, 1.0}


def test_fold_change_boundary_is_classified_as_strong(
    volcano_results,
):
    results = volcano_results.copy()

    results.loc[0, "log2_fold_change"] = 1.0
    results.loc[2, "log2_fold_change"] = -1.0

    fig = plot_volcano(results)

    observed = {}

    for trace in fig.data:
        for metabolite in trace.text:
            observed[metabolite] = trace.name

    assert observed["Strong_Up"] == "Strongly upregulated"
    assert observed["Strong_Down"] == "Strongly downregulated"


def test_zero_fold_change_is_not_up_or_down(
    volcano_results,
):
    fig = plot_volcano(volcano_results)

    observed = {}

    for trace in fig.data:
        for metabolite in trace.text:
            observed[metabolite] = trace.name

    assert (
        observed["Zero_Effect"]
        == "FDR significant, zero effect"
    )


def test_non_significant_metabolite_is_not_upregulated(
    volcano_results,
):
    fig = plot_volcano(volcano_results)

    observed = {}

    for trace in fig.data:
        for metabolite in trace.text:
            observed[metabolite] = trace.name

    assert observed["Not_Significant"] == "Not significant"


def test_plot_volcano_rejects_non_dataframe():
    with pytest.raises(TypeError):
        plot_volcano([1, 2, 3])


def test_plot_volcano_rejects_missing_columns():
    results = pd.DataFrame({
        "metabolite": ["A"],
        "pvalue_adj": [0.01],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_volcano(results)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1])
def test_plot_volcano_rejects_invalid_alpha(
    volcano_results,
    alpha,
):
    with pytest.raises(ValueError):
        plot_volcano(volcano_results, alpha=alpha)


@pytest.mark.parametrize(
    "threshold",
    [0, -1, -0.5],
)
def test_plot_volcano_rejects_nonpositive_threshold(
    volcano_results,
    threshold,
):
    with pytest.raises(ValueError):
        plot_volcano(
            volcano_results,
            fold_change_threshold=threshold,
        )


def test_plot_volcano_rejects_invalid_adjusted_pvalues():
    results = pd.DataFrame({
        "metabolite": ["A", "B"],
        "pvalue_adj": [0.01, 1.5],
        "log2_fold_change": [1.2, -1.2],
    })

    with pytest.raises(
        ValueError,
        match="Adjusted p-values must be between 0 and 1",
    ):
        plot_volcano(results)


def test_plot_volcano_rejects_empty_valid_results():
    results = pd.DataFrame({
        "metabolite": ["A"],
        "pvalue_adj": [np.nan],
        "log2_fold_change": [1.2],
    })

    with pytest.raises(
        ValueError,
        match="No valid metabolite results",
    ):
        plot_volcano(results)


def test_plot_volcano_handles_missing_optional_columns():
    results = pd.DataFrame({
        "metabolite": ["A", "B"],
        "pvalue_adj": [0.01, 0.20],
        "log2_fold_change": [1.2, -0.5],
    })

    fig = plot_volcano(results)

    assert isinstance(fig, go.Figure)


def test_plot_volcano_saves_standalone_html(
    volcano_results,
    tmp_path,
):
    output_path = tmp_path / "volcano.html"

    plot_volcano(
        volcano_results,
        output_path=output_path,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    html = output_path.read_text(encoding="utf-8")

    assert "plotly" in html.lower()
    assert "Strongly upregulated" in html


def test_plot_volcano_sets_title(volcano_results):
    fig = plot_volcano(
        volcano_results,
        title="CRC vs Healthy",
    )

    assert fig.layout.title.text == "CRC vs Healthy"


def test_plot_volcano_infers_title_from_groups(
    volcano_results,
):
    fig = plot_volcano(volcano_results)

    assert fig.layout.title.text == "Volcano Plot: C vs H"
