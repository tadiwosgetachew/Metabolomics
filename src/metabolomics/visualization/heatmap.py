
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage


GROUP_COLORS = {
    "C": "#D62728",
    "H": "#2CA02C",
    "P": "#1F77B4",
}


def _dendrogram_coordinates(linkage_matrix, orientation):
    """Convert SciPy dendrogram coordinates into Plotly coordinates."""

    result = dendrogram(
        linkage_matrix,
        orientation=orientation,
        no_plot=True,
        color_threshold=0,
    )

    x_values = []
    y_values = []

    for distances, positions in zip(
        result["dcoord"],
        result["icoord"],
    ):
        if orientation == "right":
            x_values.extend(distances + [None])
            y_values.extend(positions + [None])
        else:
            x_values.extend(positions + [None])
            y_values.extend(distances + [None])

    return result, x_values, y_values


def _sample_tick_settings(sample_names, positions, max_labels=35):
    """Limit displayed sample labels."""

    step = max(1, int(np.ceil(len(sample_names) / max_labels)))
    indices = np.arange(0, len(sample_names), step)

    return (
        positions[indices].tolist(),
        [str(sample_names[i]) for i in indices],
    )


def _metabolite_tick_settings(metabolites, positions, max_labels=45):
    """Limit displayed metabolite labels."""

    step = max(1, int(np.ceil(len(metabolites) / max_labels)))
    indices = np.arange(0, len(metabolites), step)

    return (
        positions[indices].tolist(),
        [str(metabolites[i]) for i in indices],
    )


def plot_clustered_heatmap(
    heatmap_data,
    title=None,
    linkage_method="ward",
    metric="euclidean",
    zmin=-2,
    zmax=2,
    width=1500,
    height=1100,
    show_sample_labels=True,
    max_sample_labels=35,
    max_metabolite_labels=45,
):
    """
    Generate an interactive clustered metabolomics heatmap.

    Includes:
        - Sample hierarchical clustering.
        - Metabolite hierarchical clustering.
        - Row and column dendrograms.
        - Sample group annotation strip.
        - Interactive hover with sample and metabolite identities.
        - Zoom and pan.

    Parameters
    ----------
    heatmap_data : HeatmapData
        Output of prepare_heatmap_data().
    title : str, optional
        Figure title.
    linkage_method : str
        Hierarchical clustering method. Default: ward.
    metric : str
        Distance metric. Default: euclidean.
    zmin, zmax : float
        Heatmap color scale limits.
    width, height : int
        Figure dimensions.
    show_sample_labels : bool
        Whether to display sample tick labels.
    max_sample_labels : int
        Maximum number of sample labels.
    max_metabolite_labels : int
        Maximum number of metabolite labels.

    Returns
    -------
    plotly.graph_objects.Figure
    """

    values = heatmap_data.values
    groups = heatmap_data.groups

    if values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError(
            "At least two samples and two metabolites are required."
        )

    if not values.index.equals(groups.index):
        raise ValueError("Heatmap values and groups are not aligned.")

    matrix = values.to_numpy(dtype=float)

    if not np.isfinite(matrix).all():
        raise ValueError("Heatmap contains missing or infinite values.")

    if linkage_method == "ward" and metric != "euclidean":
        raise ValueError(
            "Ward linkage requires Euclidean distance."
        )

    if max_sample_labels < 1 or max_metabolite_labels < 1:
        raise ValueError("Maximum label counts must be positive.")

    # Cluster samples and metabolites independently.
    row_linkage = linkage(
        matrix,
        method=linkage_method,
        metric=metric,
        optimal_ordering=True,
    )

    column_linkage = linkage(
        matrix.T,
        method=linkage_method,
        metric=metric,
        optimal_ordering=True,
    )

    row_tree, row_x, row_y = _dendrogram_coordinates(
        row_linkage,
        orientation="right",
    )

    column_tree, column_x, column_y = _dendrogram_coordinates(
        column_linkage,
        orientation="top",
    )

    # Reorder samples and metabolites according to dendrogram leaves.
    row_order = row_tree["leaves"]
    column_order = column_tree["leaves"]

    ordered_values = values.iloc[row_order, column_order]
    ordered_groups = groups.iloc[row_order]

    sample_names = ordered_values.index.astype(str).tolist()
    metabolite_names = ordered_values.columns.astype(str).tolist()
    group_values = ordered_groups.astype(str).tolist()

    # Dendrogram leaf positions.
    row_positions = np.arange(len(sample_names)) * 10 + 5
    column_positions = np.arange(len(metabolite_names)) * 10 + 5

    # Group annotation strip.
    unique_groups = sorted(set(group_values))

    group_codes = {
        group: index
        for index, group in enumerate(unique_groups)
    }

    annotation_colors = [
        GROUP_COLORS.get(group, "#808080")
        for group in unique_groups
    ]

    annotation_scale = []

    for index, color in enumerate(annotation_colors):
        annotation_scale.extend([
            [index / len(unique_groups), color],
            [(index + 1) / len(unique_groups), color],
        ])

    annotation_z = np.array([
        [group_codes[group]]
        for group in group_values
    ])

    annotation_customdata = np.array(group_values).reshape(-1, 1)

    # Create interactive figure layout.
    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [None, {"type": "xy"}, None],
            [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
        ],
        column_widths=[0.18, 0.76, 0.06],
        row_heights=[0.20, 0.80],
        horizontal_spacing=0.015,
        vertical_spacing=0.015,
    )

    # Sample dendrogram.
    fig.add_trace(
        go.Scatter(
            x=row_x,
            y=row_y,
            mode="lines",
            line=dict(color="#555555", width=1),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Metabolite dendrogram.
    fig.add_trace(
        go.Scatter(
            x=column_x,
            y=column_y,
            mode="lines",
            line=dict(color="#555555", width=1),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    # Actual sample, group and metabolite identities for every cell.
    customdata = np.empty(
        (len(sample_names), len(metabolite_names), 3),
        dtype=object,
    )

    for i in range(len(sample_names)):
        for j in range(len(metabolite_names)):
            customdata[i, j, 0] = sample_names[i]
            customdata[i, j, 1] = group_values[i]
            customdata[i, j, 2] = metabolite_names[j]

    # Main interactive heatmap.
    fig.add_trace(
        go.Heatmap(
            z=ordered_values.to_numpy(),
            x=column_positions,
            y=row_positions,
            customdata=customdata,
            colorscale="RdBu_r",
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(
                title="Z-score",
                len=0.75,
                y=0.48,
            ),
            hovertemplate=(
                "Sample: %{customdata[0]}<br>"
                "Group: %{customdata[1]}<br>"
                "Metabolite: %{customdata[2]}<br>"
                "Z-score: %{z:.3f}"
                "<extra></extra>"
            ),
            showscale=True,
        ),
        row=2,
        col=2,
    )

    # Group annotation strip.
    fig.add_trace(
        go.Heatmap(
            z=annotation_z,
            x=[0],
            y=row_positions,
            customdata=annotation_customdata,
            colorscale=annotation_scale,
            zmin=-0.5,
            zmax=len(unique_groups) - 0.5,
            showscale=False,
            hovertemplate=(
                "Sample: %{y}<br>"
                "Group: %{customdata}<br>"
                "<extra></extra>"
            ),
        ),
        row=2,
        col=3,
    )

    # Group legend.
    for group in unique_groups:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    size=9,
                    color=GROUP_COLORS.get(group, "#808080"),
                ),
                name=f"Group {group}",
                showlegend=True,
            )
        )

    # Sample labels.
    if show_sample_labels:
        sample_ticks, sample_text = _sample_tick_settings(
            sample_names,
            row_positions,
            max_sample_labels,
        )
    else:
        sample_ticks, sample_text = [], []

    # Metabolite labels.
    metabolite_ticks, metabolite_text = _metabolite_tick_settings(
        metabolite_names,
        column_positions,
        max_metabolite_labels,
    )

    # Main heatmap axes.
    fig.update_xaxes(
        tickmode="array",
        tickvals=metabolite_ticks,
        ticktext=metabolite_text,
        tickangle=45,
        title_text="Metabolites",
        range=[0, len(metabolite_names) * 10],
        row=2,
        col=2,
    )

    fig.update_yaxes(
        tickmode="array",
        tickvals=sample_ticks,
        ticktext=sample_text,
        title_text="Samples",
        range=[0, len(sample_names) * 10],
        row=2,
        col=2,
    )

    # Sample dendrogram axes.
    fig.update_xaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        range=[0, max(row_linkage[:, 2]) * 1.05],
        row=2,
        col=1,
    )

    fig.update_yaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        range=[0, len(sample_names) * 10],
        row=2,
        col=1,
    )

    # Metabolite dendrogram axes.
    fig.update_xaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        range=[0, len(metabolite_names) * 10],
        row=1,
        col=2,
    )

    fig.update_yaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        range=[0, max(column_linkage[:, 2]) * 1.05],
        row=1,
        col=2,
    )

    # Group annotation axes.
    fig.update_xaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        row=2,
        col=3,
    )

    fig.update_yaxes(
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        range=[0, len(sample_names) * 10],
        row=2,
        col=3,
    )

    if title is None:
        title = (
            f"Clustered Metabolomics Heatmap "
            f"({len(sample_names)} samples, "
            f"{len(metabolite_names)} metabolites)"
        )

    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        width=width,
        height=height,
        hovermode="closest",
        legend=dict(
            title="Sample groups",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(
            l=90,
            r=60,
            t=120,
            b=140,
        ),
    )

    return fig


def save_clustered_heatmap(fig, output_path):
    """Save an interactive heatmap as a self-contained HTML file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.write_html(
        str(output_path),
        include_plotlyjs=True,
        full_html=True,
    )

    return output_path
