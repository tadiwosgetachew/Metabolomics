
"""Tests for pathway visualization functions."""

import pandas as pd
import pytest
import plotly.graph_objects as go

from metabolomics.visualization.pathway import (
    plot_pathway_significance,
    plot_pathway_fdr_comparison,
    plot_pathway_impact,
    plot_pathway_overlap,
    save_pathway_figures,
)



@pytest.fixture
def enrichment_data():
    return pd.DataFrame({
        "pathway": [
            "Biotin metabolism",
            "Citrate cycle",
            "Fatty acid metabolism",
            "Amino acid metabolism",
        ],
        "raw_p": [0.012, 0.0002, 0.15, 0.004],
        "fdr": [0.061265, 0.001, 0.20, 0.03],
        "holm_adjust": [0.10, 0.005, 0.30, 0.04],
        "hits": [3, 5, 2, 4],
        "total": [28, 20, 15, 25],
        "expected": [1.5, 1.2, 1.0, 2.0],
        "impact": [0.45, 0.80, 0.15, 0.60],
        "significant_fdr": [False, True, False, True],
        "significant_holm": [False, True, False, True],
    })

@pytest.fixture
def enrichment_data():
    return pd.DataFrame({
        "pathway": [
            "Biotin metabolism",
            "Citrate cycle",
            "Fatty acid metabolism",
            "Amino acid metabolism",
        ],
        "raw_p": [0.012, 0.0002, 0.15, 0.004],
        "fdr": [0.061265, 0.001, 0.20, 0.03],
        "holm_adjust": [0.10, 0.005, 0.30, 0.04],
        "hits": [3, 5, 2, 4],
        "total": [28, 20, 15, 25],
        "expected": [1.5, 1.2, 1.0, 2.0],
        "impact": [0.45, 0.80, 0.15, 0.60],
        "significant_fdr": [False, True, False, True],
        "significant_holm": [False, True, False, True],
    })



@pytest.fixture
def network_data():
    return pd.DataFrame({
        "pathway": [
            "Biotin metabolism",
            "Citrate cycle",
            "Fatty acid metabolism",
            "Amino acid metabolism",
        ],
        "fdr": [0.0191, 0.002, 0.25, 0.08],
        "hits": [3, 5, 2, 4],
        "total": [28, 20, 15, 25],
        "expected": [1.5, 1.2, 1.0, 2.0],
        "significant_fdr": [True, True, False, False],
    })


def test_significance_plot_returns_figure(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_significance(
        enrichment_data,
        network_data,
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_fdr_comparison_returns_figure(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_fdr_comparison(
        enrichment_data,
        network_data,
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_impact_plot_returns_figure(enrichment_data):
    fig = plot_pathway_impact(enrichment_data)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_overlap_plot_returns_figure(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_overlap(
        enrichment_data,
        network_data,
    )

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_significance_plot_contains_both_sources(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_significance(
        enrichment_data,
        network_data,
    )

    sources = {
        value
        for trace in fig.data
        if trace.x is not None
        for value in trace.x
}

    assert "Conventional enrichment" in sources
    assert "Functional network" in sources


def test_significance_plot_preserves_source_classifications(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_significance(
        enrichment_data,
        network_data,
    )

    classifications = {
        value
        for trace in fig.data
        for value in (trace.name,)
    }

    assert "Significant (BH-FDR < 0.05)" in classifications
    assert "Not significant (BH-FDR >= 0.05)" in classifications


def test_fdr_comparison_uses_shared_pathways_only(
    enrichment_data,
    network_data,
):
    network = network_data[
        network_data["pathway"] != "Biotin metabolism"
    ].copy()

    fig = plot_pathway_fdr_comparison(
        enrichment_data,
        network,
    )

    plotted_pathways = {
        value
        for trace in fig.data
        for value in (trace.text or [])
    }

    assert "Biotin metabolism" not in plotted_pathways


def test_fdr_comparison_has_threshold_lines(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_fdr_comparison(
        enrichment_data,
        network_data,
    )

    assert len(fig.layout.shapes) >= 2


def test_fdr_values_are_not_combined(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_fdr_comparison(
        enrichment_data,
        network_data,
    )

    all_y = [
        value
        for trace in fig.data
        for value in (trace.y or [])
    ]

    assert len(all_y) > 0

    # The plot uses transformed network FDR values.
    expected = -1 * __import__("math").log10(0.0191)

    assert any(
        abs(value - expected) < 1e-8
        for value in all_y
    )


def test_overlap_counts_sum_to_union_size(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_overlap(
        enrichment_data,
        network_data,
    )

    counts = [
        value
        for trace in fig.data
        if trace.y is not None
        for value in trace.y
    ]

    assert sum(counts) == 4

def test_overlap_detects_network_only_significance(
    enrichment_data,
    network_data,
):
    fig = plot_pathway_overlap(
        enrichment_data,
        network_data,
    )

    results = {}

    for trace in fig.data:
        if trace.x is None or trace.y is None:
            continue

        for category, count in zip(trace.x, trace.y):
            results[category] = count

    assert results["Network only"] == 1


def test_impact_plot_uses_conventional_enrichment_only(
    enrichment_data,
):
    fig = plot_pathway_impact(enrichment_data)

    assert "Conventional Pathway Enrichment Impact" in (
        fig.layout.title.text
    )


def test_impact_plot_respects_top_n(enrichment_data):
    fig = plot_pathway_impact(
        enrichment_data,
        top_n=2,
    )

    assert len(fig.data[0].x) == 2


def test_impact_plot_rejects_missing_impact(
    enrichment_data,
):
    data = enrichment_data.drop(columns=["impact"])

    with pytest.raises(ValueError, match="impact"):
        plot_pathway_impact(data)


def test_impact_plot_rejects_empty_data(
    enrichment_data,
):
    data = enrichment_data.iloc[0:0].copy()

    with pytest.raises(ValueError, match="empty"):
        plot_pathway_impact(data)


def test_impact_plot_rejects_invalid_top_n(
    enrichment_data,
):
    with pytest.raises(ValueError, match="top_n"):
        plot_pathway_impact(
            enrichment_data,
            top_n=0,
        )


def test_validation_rejects_missing_enrichment_column(
    enrichment_data,
    network_data,
):
    data = enrichment_data.drop(columns=["fdr"])

    with pytest.raises(ValueError, match="missing columns"):
        plot_pathway_significance(
            data,
            network_data,
        )


def test_validation_rejects_missing_network_column(
    enrichment_data,
    network_data,
):
    data = network_data.drop(columns=["significant_fdr"])

    with pytest.raises(ValueError, match="missing columns"):
        plot_pathway_significance(
            enrichment_data,
            data,
        )


def test_validation_rejects_empty_enrichment(
    enrichment_data,
    network_data,
):
    data = enrichment_data.iloc[0:0].copy()

    with pytest.raises(ValueError, match="empty"):
        plot_pathway_significance(
            data,
            network_data,
        )


def test_validation_rejects_empty_network(
    enrichment_data,
    network_data,
):
    data = network_data.iloc[0:0].copy()

    with pytest.raises(ValueError, match="empty"):
        plot_pathway_significance(
            enrichment_data,
            data,
        )


def test_validation_rejects_duplicate_pathways(
    enrichment_data,
    network_data,
):
    data = pd.concat(
        [enrichment_data, enrichment_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate"):
        plot_pathway_significance(
            data,
            network_data,
        )


def test_validation_rejects_invalid_fdr(
    enrichment_data,
    network_data,
):
    data = enrichment_data.copy()
    data.loc[0, "fdr"] = 1.5

    with pytest.raises(ValueError, match="outside"):
        plot_pathway_significance(
            data,
            network_data,
        )


def test_validation_rejects_non_numeric_fdr(
    enrichment_data,
    network_data,
):
    data = enrichment_data.copy()
    data["fdr"] = data["fdr"].astype(object)
    data.loc[0, "fdr"] = "invalid"

    with pytest.raises(ValueError, match="invalid FDR"):
        plot_pathway_significance(
            data,
            network_data,
        )


def test_save_pathway_figures_creates_html_files(
    enrichment_data,
    network_data,
    tmp_path,
):
    saved = save_pathway_figures(
        enrichment_data,
        network_data,
        output_dir=str(tmp_path),
        export_png=False,
    )

    expected_names = {
    "pathway_significance_html",
    "pathway_fdr_comparison_html",
    "pathway_impact_html",
    "pathway_overlap_html",
    "pathway_significance_vs_impact_html",
}

    assert set(saved) == expected_names

    for filepath in saved.values():
        path = tmp_path / filepath.split("/")[-1]

        assert path.exists()
        assert path.stat().st_size > 0

        content = path.read_text(encoding="utf-8")

        assert "Statistical note:" in content


def test_save_pathway_figures_does_not_export_png_by_default(
    enrichment_data,
    network_data,
    tmp_path,
):
    saved = save_pathway_figures(
        enrichment_data,
        network_data,
        output_dir=str(tmp_path),
    )

    assert all(
        key.endswith("_html")
        for key in saved
    )


def test_significance_vs_impact_returns_plotly_figure(
    enrichment_data,
):
    from metabolomics.visualization.pathway import (
        plot_pathway_significance_vs_impact,
    )

    import plotly.graph_objects as go

    fig = plot_pathway_significance_vs_impact(
        enrichment_data,
    )

    assert isinstance(fig, go.Figure)


def test_significance_vs_impact_uses_correct_axes(
    enrichment_data,
):
    from metabolomics.visualization.pathway import (
        plot_pathway_significance_vs_impact,
    )

    fig = plot_pathway_significance_vs_impact(
        enrichment_data,
    )

    assert fig.layout.xaxis.title.text == "Pathway Impact"
    assert fig.layout.yaxis.title.text == "-log10(Raw p-value)"


def test_significance_vs_impact_contains_threshold(
    enrichment_data,
):
    from metabolomics.visualization.pathway import (
        plot_pathway_significance_vs_impact,
    )

    import numpy as np

    fig = plot_pathway_significance_vs_impact(
        enrichment_data,
    )

    expected_threshold = -np.log10(0.05)

    assert any(
        np.isclose(
            shape.y0,
            expected_threshold,
        )
        for shape in fig.layout.shapes
    )


def test_significance_vs_impact_rejects_missing_columns(
    enrichment_data,
):
    from metabolomics.visualization.pathway import (
        plot_pathway_significance_vs_impact,
    )

    invalid = enrichment_data.drop(
        columns=["impact"],
    )

    with pytest.raises(ValueError, match="missing required columns"):
        plot_pathway_significance_vs_impact(invalid)


def test_significance_vs_impact_rejects_empty_data(
    enrichment_data,
):
    from metabolomics.visualization.pathway import (
        plot_pathway_significance_vs_impact,
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        plot_pathway_significance_vs_impact(
            enrichment_data.iloc[0:0],
        )


def test_save_pathway_figures_includes_significance_vs_impact(
    enrichment_data,
    network_data,
    tmp_path,
):
    from metabolomics.visualization.pathway import (
        save_pathway_figures,
    )

    saved = save_pathway_figures(
        enrichment_data,
        network_data,
        output_dir=str(tmp_path),
    )

    key = "pathway_significance_vs_impact_html"

    assert key in saved
    assert (tmp_path / "pathway_significance_vs_impact.html").exists()
