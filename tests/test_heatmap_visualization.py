
import numpy as np
import pandas as pd

from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)


def make_heatmap_data():
    """Create synthetic data for visualization tests."""

    rng = np.random.default_rng(123)

    sample_ids = [f"sample_{i:02d}" for i in range(12)]

    metabolite_names = [
        f"Metabolite_{i}" for i in range(6)
    ]

    X = pd.DataFrame(
        rng.lognormal(
            mean=2,
            sigma=0.6,
            size=(12, 6),
        ),
        index=sample_ids,
        columns=metabolite_names,
    )

    groups = pd.Series(
        ["C"] * 4 + ["H"] * 4 + ["P"] * 4,
        index=sample_ids,
    )

    return prepare_heatmap_data(
        X=X,
        groups=groups,
        scaling="zscore",
    )


def test_clustered_heatmap_is_created():
    heatmap_data = make_heatmap_data()

    fig = plot_clustered_heatmap(
        heatmap_data,
        title="Synthetic Metabolomics Heatmap",
    )

    assert fig is not None
    assert len(fig.data) > 0

    # Confirm that a heatmap trace exists.
    assert any(
        trace.type == "heatmap"
        for trace in fig.data
    )


def test_clustered_heatmap_contains_dendrogram_traces():
    heatmap_data = make_heatmap_data()

    fig = plot_clustered_heatmap(heatmap_data)

    # The clustered heatmap should include line traces
    # for the row and column dendrograms.
    scatter_traces = [
        trace
        for trace in fig.data
        if trace.type == "scatter"
    ]

    assert len(scatter_traces) >= 2


def test_heatmap_contains_sample_and_metabolite_labels():
    heatmap_data = make_heatmap_data()

    fig = plot_clustered_heatmap(heatmap_data)

    heatmap_traces = [
        trace
        for trace in fig.data
        if trace.type == "heatmap"
    ]

    assert len(heatmap_traces) >= 1

    main_heatmap = max(
        heatmap_traces,
        key=lambda trace: len(trace.z),
    )

    assert len(main_heatmap.z) == 12
    assert len(main_heatmap.z[0]) == 6


def test_heatmap_html_export(tmp_path):
    heatmap_data = make_heatmap_data()

    fig = plot_clustered_heatmap(
        heatmap_data,
        title="HTML Export Test",
    )

    output_path = tmp_path / "test_heatmap.html"

    save_clustered_heatmap(fig, output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    html = output_path.read_text(
        encoding="utf-8"
    )

    assert "plotly" in html.lower()
