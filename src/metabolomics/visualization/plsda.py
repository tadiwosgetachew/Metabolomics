
"""Interactive visualizations for PLS-DA results."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .pca import GROUP_COLORS


def _validate_scores_groups(scores, groups):
    """Validate and align PLS-DA scores and group labels."""

    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame.")

    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")

    if scores.empty or scores.shape[1] < 1:
        raise ValueError("At least one PLS-DA component is required.")

    if not scores.index.is_unique or not groups.index.is_unique:
        raise ValueError("Sample indexes must be unique.")

    if not scores.index.equals(groups.index):
        raise ValueError("scores and groups indexes must align.")

    if scores.isna().any().any():
        raise ValueError("scores must not contain missing values.")

    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("scores must contain finite values.")

    if groups.isna().any():
        raise ValueError("groups must not contain missing values.")


def _group_palette(groups):
    """Return consistent colors for the observed groups."""

    return {
        group: GROUP_COLORS.get(group, "#808080")
        for group in groups.astype(str).unique()
    }


def plot_plsda_scores(
    scores,
    groups,
    title="PLS-DA Scores: PLS1 vs PLS2",
    x_range=None,
    y_range=None,
):
    """Plot PLS1 against PLS2."""

    _validate_scores_groups(scores, groups)

    if scores.shape[1] < 2:
        raise ValueError("At least two components are required for a 2D plot.")

    plot_data = scores.iloc[:, :2].copy()
    component_names = list(plot_data.columns)

    plot_data.columns = ["PLS1", "PLS2"]
    plot_data["Group"] = groups.astype(str)
    plot_data["Sample"] = scores.index.astype(str)

    palette = _group_palette(plot_data["Group"])

    fig = px.scatter(
        plot_data,
        x="PLS1",
        y="PLS2",
        color="Group",
        color_discrete_map=palette,
        category_orders={
            "Group": sorted(plot_data["Group"].unique())
        },
        custom_data=["Sample", "Group"],
        title=title,
        labels={
            "PLS1": f"{component_names[0]} score",
            "PLS2": f"{component_names[1]} score",
        },
    )

    fig.update_traces(
        marker=dict(size=9, opacity=0.8),
        hovertemplate=(
            "<b>Sample:</b> %{customdata[0]}<br>"
            "<b>Group:</b> %{customdata[1]}<br>"
            "<b>PLS1:</b> %{x:.4f}<br>"
            "<b>PLS2:</b> %{y:.4f}"
            "<extra></extra>"
        ),
    )

    fig.update_layout(
        template="plotly_white",
        legend_title_text="Group",
        hovermode="closest",
    )

    if x_range is not None:
        fig.update_xaxes(range=x_range)

    if y_range is not None:
        fig.update_yaxes(range=y_range)

    return fig


def plot_plsda_scores_by_group(
    scores,
    groups,
    component="PLS1",
    title="PLS-DA Scores by Group",
):
    """Plot the distribution of one PLS component across groups."""

    _validate_scores_groups(scores, groups)

    if component not in scores.columns:
        raise ValueError(
            f"Component '{component}' not found in scores."
        )

    plot_data = pd.DataFrame(
        {
            "Score": scores[component].to_numpy(),
            "Group": groups.astype(str).to_numpy(),
            "Sample": scores.index.astype(str),
        },
        index=scores.index,
    )

    palette = _group_palette(plot_data["Group"])

    fig = px.strip(
        plot_data,
        x="Score",
        y="Group",
        color="Group",
        color_discrete_map=palette,
        category_orders={
            "Group": sorted(plot_data["Group"].unique())
        },
        custom_data=["Sample", "Group"],
        title=title,
        labels={
            "Score": f"{component} score",
            "Group": "Group",
        },
    )

    fig.update_traces(
        marker=dict(size=9, opacity=0.75),
        hovertemplate=(
            "<b>Sample:</b> %{customdata[0]}<br>"
            "<b>Group:</b> %{customdata[1]}<br>"
            f"<b>{component}:</b> %{{x:.4f}}"
            "<extra></extra>"
        ),
    )

    fig.update_layout(
        template="plotly_white",
        legend_title_text="Group",
        hovermode="closest",
    )

    return fig


def plot_plsda_vip(
    vip_scores,
    top_n=20,
    title="PLS-DA Variable Importance (VIP)",
):
    """Plot the top VIP features with metabolite names on hover."""

    if not isinstance(vip_scores, pd.Series):
        raise TypeError("vip_scores must be a pandas Series.")

    if vip_scores.empty:
        raise ValueError("vip_scores cannot be empty.")

    if not vip_scores.index.is_unique:
        raise ValueError("VIP feature names must be unique.")

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n < 1
    ):
        raise ValueError("top_n must be a positive integer.")

    values = pd.to_numeric(vip_scores, errors="coerce")

    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("VIP scores must contain finite numeric values.")

    if (values < 0).any():
        raise ValueError("VIP scores cannot be negative.")

    data = (
        values.sort_values(ascending=False)
        .head(top_n)
        .rename("VIP")
        .reset_index()
    )

    data.columns = ["Metabolite", "VIP"]
    data = data.iloc[::-1].reset_index(drop=True)
    data["Rank"] = [f"#{i}" for i in range(len(data), 0, -1)]

    fig = go.Figure(
        go.Bar(
            x=data["VIP"],
            y=data["Rank"],
            orientation="h",
            marker=dict(color="#4472C4"),
            customdata=data[["Metabolite", "Rank"]].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "VIP: %{x:.4f}<br>"
                "Rank: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=1,
        line_dash="dash",
        line_color="red",
        annotation_text="VIP = 1",
    )

    fig.update_layout(
        title=title,
        xaxis_title="VIP score",
        yaxis_title="Feature rank",
        template="plotly_white",
        showlegend=False,
    )

    return fig


def save_plsda_figures(
    result,
    groups,
    output_dir,
    top_n=20,
):
    """Save PLS-DA score and VIP visualizations as HTML."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scores_2d_path = None

    if result.scores.shape[1] >= 2:
        scores_2d_fig = plot_plsda_scores(
            result.scores,
            groups,
        )
        scores_2d_path = output_dir / "plsda_scores_2d.html"
        scores_2d_fig.write_html(
            scores_2d_path,
            include_plotlyjs=True,
        )

    scores_group_fig = plot_plsda_scores_by_group(
        result.scores,
        groups,
        component=result.scores.columns[0],
    )

    scores_group_path = output_dir / "plsda_scores_by_group.html"
    scores_group_fig.write_html(
        scores_group_path,
        include_plotlyjs=True,
    )

    vip_fig = plot_plsda_vip(
        result.vip_scores,
        top_n=top_n,
    )

    vip_path = output_dir / "plsda_vip.html"
    vip_fig.write_html(
        vip_path,
        include_plotlyjs=True,
    )

    return {
        "scores_2d": scores_2d_path,
        "scores_by_group": scores_group_path,
        "vip": vip_path,
    }
