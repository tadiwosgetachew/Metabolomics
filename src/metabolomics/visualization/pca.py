
"""Interactive PCA visualizations for metabolomics analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Consistent group colors across all PCA figures
GROUP_COLORS = {
    "C": "#D62728",  # CRC
    "H": "#2CA02C",  # Healthy
    "P": "#1F77B4",  # Polyp
}


def _validate_scores(scores, groups):
    """Validate and combine PCA scores with sample group labels."""
    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame.")

    if not {"PC1", "PC2"}.issubset(scores.columns):
        raise ValueError("scores must contain PC1 and PC2.")

    if not scores.index.is_unique:
        raise ValueError("PCA score indices must be unique.")

    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")

    if not groups.index.is_unique:
        raise ValueError("Group indices must be unique.")

    groups = groups.reindex(scores.index)

    if groups.isna().any():
        raise ValueError("Some PCA samples have no corresponding group.")

    values = scores[["PC1", "PC2"]].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("PCA scores must contain finite values.")

    data = scores[["PC1", "PC2"]].copy()
    data["Group"] = groups.astype(str)
    data.index.name = "Sample"

    return data.reset_index()


def _get_variance(explained_variance, component):
    """Get explained variance percentage for a component."""
    required = {"component", "explained_variance_ratio"}

    if not required.issubset(explained_variance.columns):
        raise ValueError(
            "Explained variance table must contain component and "
            "explained_variance_ratio."
        )

    values = explained_variance.loc[
        explained_variance["component"].astype(str) == component,
        "explained_variance_ratio",
    ]

    if values.empty:
        raise ValueError(f"{component} not found in explained variance.")

    return float(values.iloc[0]) * 100


def plot_pca_scores(scores, groups, explained_variance,
                    title="PCA scores plot"):
    """Create an interactive PCA sample scores plot."""
    data = _validate_scores(scores, groups)

    pc1 = _get_variance(explained_variance, "PC1")
    pc2 = _get_variance(explained_variance, "PC2")

    colors = {
        group: color
        for group, color in GROUP_COLORS.items()
        if group in data["Group"].unique()
    }

    fig = px.scatter(
        data,
        x="PC1",
        y="PC2",
        color="Group",
        color_discrete_map=colors,
        hover_name="Sample",
        title=title,
        labels={
            "PC1": f"PC1 ({pc1:.2f}% variance)",
            "PC2": f"PC2 ({pc2:.2f}% variance)",
        },
    )

    fig.update_traces(
        marker=dict(size=9, opacity=0.8)
    )

    fig.update_layout(
        template="plotly_white",
        legend_title_text="Clinical group",
    )

    fig.add_hline(
        y=0,
        line_dash="dot",
        line_color="grey",
        opacity=0.5,
    )

    fig.add_vline(
        x=0,
        line_dash="dot",
        line_color="grey",
        opacity=0.5,
    )

    return fig


def plot_pca_scree(explained_variance,
                   title="PCA explained variance"):
    """Create a scree plot showing individual and cumulative variance."""
    required = {
        "component",
        "explained_variance_ratio",
        "cumulative_explained_variance",
    }

    if not required.issubset(explained_variance.columns):
        raise ValueError(
            f"Explained variance table must contain {required}."
        )

    data = explained_variance.copy()

    data["individual_percent"] = (
        data["explained_variance_ratio"] * 100
    )

    data["cumulative_percent"] = (
        data["cumulative_explained_variance"] * 100
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=data["component"],
            y=data["individual_percent"],
            name="Individual variance",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=data["component"],
            y=data["cumulative_percent"],
            mode="lines+markers",
            name="Cumulative variance",
            yaxis="y2",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Principal component",
        yaxis_title="Individual variance (%)",
        yaxis2=dict(
            title="Cumulative variance (%)",
            overlaying="y",
            side="right",
            rangemode="tozero",
        ),
        template="plotly_white",
    )

    return fig



def plot_pca_loadings(loadings, top_n=20,
                      title="PCA metabolite loadings"):
    """Visualize strongest metabolite loadings with hover-only labels."""
    if not isinstance(loadings, pd.DataFrame):
        raise TypeError("loadings must be a pandas DataFrame.")

    if not {"PC1", "PC2"}.issubset(loadings.columns):
        raise ValueError("Loadings must contain PC1 and PC2.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    data = loadings[["PC1", "PC2"]].copy()

    data = data.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    data["magnitude"] = np.sqrt(
        data["PC1"] ** 2 + data["PC2"] ** 2
    )

    data = data.nlargest(top_n, "magnitude")
    data = data.sort_values("magnitude")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["PC1"],
            y=data["PC2"],
            mode="markers",
            marker=dict(
                size=9,
                color=data["magnitude"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Loading magnitude"),
            ),
            customdata=data.index.astype(str),
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                "PC1 loading: %{x:.4f}<br>"
                "PC2 loading: %{y:.4f}<br>"
                "Magnitude: %{marker.color:.4f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="PC1 loading",
        yaxis_title="PC2 loading",
        template="plotly_white",
    )

    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.add_vline(x=0, line_dash="dot", line_color="grey")

    return fig




def plot_pca_biplot(scores, loadings, groups,
                    explained_variance, top_n=12,
                    title="PCA biplot"):
    """Create a descriptive biplot with sample scores and loading vectors.

    Loading arrows are rescaled for display only. Their direction is retained.
    Metabolite names and loading values are shown on hover.
    """
    data = _validate_scores(scores, groups)

    fig = px.scatter(
        data,
        x="PC1",
        y="PC2",
        color="Group",
        color_discrete_map={
            group: color
            for group, color in GROUP_COLORS.items()
            if group in data["Group"].unique()
        },
        hover_name="Sample",
        title=title,
    )

    fig.update_traces(marker=dict(size=7, opacity=0.65))

    selected = loadings[["PC1", "PC2"]].copy()
    selected = selected.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    selected["magnitude"] = np.sqrt(
        selected["PC1"] ** 2 + selected["PC2"] ** 2
    )

    selected = selected.nlargest(top_n, "magnitude")

    score_x_range = data["PC1"].max() - data["PC1"].min()
    score_y_range = data["PC2"].max() - data["PC2"].min()

    max_x = selected["PC1"].abs().max()
    max_y = selected["PC2"].abs().max()

    factors = []

    if max_x > 0:
        factors.append(0.35 * score_x_range / max_x)

    if max_y > 0:
        factors.append(0.35 * score_y_range / max_y)

    scale = min(factors) if factors else 1.0

    loading_x = []
    loading_y = []
    metabolite_names = []
    original_pc1 = []
    original_pc2 = []

    for metabolite, row in selected.iterrows():
        x = float(row["PC1"] * scale)
        y = float(row["PC2"] * scale)

        loading_x.append(x)
        loading_y.append(y)
        metabolite_names.append(str(metabolite))
        original_pc1.append(float(row["PC1"]))
        original_pc2.append(float(row["PC2"]))

        # Preserve the loading vector as an arrow, without a visible label.
        fig.add_annotation(
            x=x,
            y=y,
            ax=0,
            ay=0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowwidth=1,
            arrowcolor="#555555",
            text="",
        )

    # Invisible labels are replaced by hover-enabled endpoint markers.
    fig.add_trace(
        go.Scatter(
            x=loading_x,
            y=loading_y,
            mode="markers",
            name="Metabolite loadings",
            marker=dict(
                size=8,
                color="#555555",
                opacity=0.85,
            ),
            customdata=list(zip(
                metabolite_names,
                original_pc1,
                original_pc2,
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "PC1 loading: %{customdata[1]:.4f}<br>"
                "PC2 loading: %{customdata[2]:.4f}"
                "<extra>Metabolite</extra>"
            ),
        )
    )

    pc1 = _get_variance(explained_variance, "PC1")
    pc2 = _get_variance(explained_variance, "PC2")

    fig.update_layout(
        xaxis_title=f"PC1 ({pc1:.2f}%)",
        yaxis_title=f"PC2 ({pc2:.2f}%)",
        template="plotly_white",
    )

    return fig



def save_pca_figures(scores, loadings, explained_variance,
                     groups, output_dir, prefix="pca",
                     export_png=False):
    """Save four interactive HTML figures and optionally PNG versions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = {
        "scores": plot_pca_scores(
            scores, groups, explained_variance,
            title=f"{prefix}: PCA scores",
        ),
        "scree": plot_pca_scree(
            explained_variance,
            title=f"{prefix}: explained variance",
        ),
        "loadings": plot_pca_loadings(
            loadings,
            title=f"{prefix}: metabolite loadings",
        ),
        "biplot": plot_pca_biplot(
            scores, loadings, groups, explained_variance,
            title=f"{prefix}: PCA biplot",
        ),
    }

    saved_files = []

    for name, figure in figures.items():
        html_path = output_dir / f"{name}.html"

        figure.write_html(
            html_path,
            include_plotlyjs=True,
        )

        saved_files.append(html_path)

        if export_png:
            png_path = output_dir / f"{name}.png"

            try:
                figure.write_image(png_path, scale=2)
                saved_files.append(png_path)
            except (ValueError, RuntimeError, ImportError) as exc:
                print(
                    "PNG export skipped. Install a compatible Kaleido "
                    f"version to enable it. Details: {exc}"
                )

    return saved_files
