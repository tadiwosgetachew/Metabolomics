
"""Visualization functions for conventional and network pathway analyses."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PATHWAY_SOURCES = [
    "Conventional enrichment",
    "Functional network",
]

SIGNIFICANCE_LABELS = [
    "Significant in both",
    "Conventional only",
    "Network only",
    "Not significant in either",
]

SIGNIFICANCE_COLORS = {
    "Significant in both": "#1B7837",
    "Conventional only": "#377EB8",
    "Network only": "#E69F00",
    "Not significant in either": "#BDBDBD",
}

PATHWAY_STATISTICAL_CAPTION = (
    "Conventional pathway enrichment and functional pathway network "
    "analysis are distinct analytical procedures. Their source-specific "
    "BH-FDR values are retained separately and are not combined. "
    "Statistical significance is defined as BH-FDR < 0.05 unless "
    "otherwise stated. Conventional enrichment impact scores are "
    "reported only for the conventional enrichment analysis."
)


def _validate_pathway_data(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
) -> None:
    """Validate standardized pathway-analysis DataFrames."""

    if not isinstance(enrichment, pd.DataFrame):
        raise TypeError("enrichment must be a pandas DataFrame.")

    if not isinstance(network, pd.DataFrame):
        raise TypeError("network must be a pandas DataFrame.")

    if enrichment.empty:
        raise ValueError("Conventional enrichment data is empty.")

    if network.empty:
        raise ValueError("Functional network data is empty.")

    required_enrichment = {
        "pathway",
        "fdr",
        "significant_fdr",
    }

    required_network = {
        "pathway",
        "fdr",
        "significant_fdr",
    }

    missing_enrichment = (
        required_enrichment - set(enrichment.columns)
    )

    missing_network = (
        required_network - set(network.columns)
    )

    if missing_enrichment:
        raise ValueError(
            "Conventional enrichment data is missing columns: "
            f"{sorted(missing_enrichment)}"
        )

    if missing_network:
        raise ValueError(
            "Functional network data is missing columns: "
            f"{sorted(missing_network)}"
        )

    for name, df in [
        ("Conventional enrichment", enrichment),
        ("Functional network", network),
    ]:
        if df["pathway"].isna().any():
            raise ValueError(
                f"{name} contains missing pathway names."
            )

        if df["pathway"].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"{name} contains empty pathway names."
            )

        if df["pathway"].duplicated().any():
            raise ValueError(
                f"{name} contains duplicate pathway names."
            )

        fdr = pd.to_numeric(df["fdr"], errors="coerce")

        if fdr.isna().any() or not np.isfinite(fdr).all():
            raise ValueError(
                f"{name} contains invalid FDR values."
            )

        if not fdr.between(0, 1).all():
            raise ValueError(
                f"{name} contains FDR values outside [0, 1]."
            )

        if df["significant_fdr"].isna().any():
            raise ValueError(
                f"{name} contains missing significance classifications."
            )


def _prepare_comparison(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
) -> pd.DataFrame:
    """Prepare source-specific pathway statistics for plotting."""

    _validate_pathway_data(enrichment, network)

    enrichment_columns = [
        "pathway",
        "fdr",
        "significant_fdr",
    ]

    network_columns = [
        "pathway",
        "fdr",
        "significant_fdr",
    ]

    for column in ["hits", "total", "expected", "impact"]:
        if column in enrichment.columns:
            enrichment_columns.append(column)

    for column in ["hits", "total", "expected"]:
        if column in network.columns:
            network_columns.append(column)

    conventional = enrichment[
        enrichment_columns
    ].copy()

    functional = network[
        network_columns
    ].copy()

    conventional = conventional.rename(
        columns={
            column: f"{column}_conventional"
            for column in conventional.columns
            if column != "pathway"
        }
    )

    functional = functional.rename(
        columns={
            column: f"{column}_network"
            for column in functional.columns
            if column != "pathway"
        }
    )

    comparison = conventional.merge(
        functional,
        on="pathway",
        how="outer",
        validate="one_to_one",
    )

    comparison["present_conventional"] = (
        comparison["fdr_conventional"].notna()
    )

    comparison["present_network"] = (
        comparison["fdr_network"].notna()
    )

    comparison["significant_conventional"] = (
        comparison["significant_fdr_conventional"]
        .eq(True)
        .astype(bool)
    )

    comparison["significant_network"] = (
        comparison["significant_fdr_network"]
        .eq(True)
        .astype(bool)
    )

    conditions = [
        (
            comparison["significant_conventional"]
            & comparison["significant_network"]
        ),
        (
            comparison["significant_conventional"]
            & ~comparison["significant_network"]
        ),
        (
            ~comparison["significant_conventional"]
            & comparison["significant_network"]
        ),
    ]

    comparison["significance_category"] = np.select(
        conditions,
        SIGNIFICANCE_LABELS[:3],
        default=SIGNIFICANCE_LABELS[3],
    )

    comparison["significance_category"] = pd.Categorical(
        comparison["significance_category"],
        categories=SIGNIFICANCE_LABELS,
        ordered=True,
    )

    comparison["fdr_difference_network_minus_conventional"] = (
        comparison["fdr_network"]
        - comparison["fdr_conventional"]
    )

    return comparison


def _shorten_label(
    value: str,
    max_chars: int = 38,
) -> str:
    """Shorten pathway labels for display."""

    value = str(value)

    if len(value) <= max_chars:
        return value

    return value[:max_chars - 3].rstrip() + "..."


def plot_pathway_significance(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
    title: str = "Pathway Significance Across Analytical Methods",
) -> go.Figure:
    """Compare pathway significance classifications by source.

    Each source retains its own BH-FDR classification.
    """

    comparison = _prepare_comparison(
        enrichment,
        network,
    )

    plot_data = comparison.melt(
        id_vars=["pathway"],
        value_vars=[
            "significant_conventional",
            "significant_network",
        ],
        var_name="source",
        value_name="significant",
    )

    plot_data["source"] = plot_data["source"].map(
        {
            "significant_conventional": "Conventional enrichment",
            "significant_network": "Functional network",
        }
    )

    plot_data["classification"] = np.where(
        plot_data["significant"],
        "Significant (BH-FDR < 0.05)",
        "Not significant (BH-FDR >= 0.05)",
    )

    plot_data["display_name"] = (
        plot_data["pathway"].apply(_shorten_label)
    )

    pathway_order = (
        comparison.sort_values(
            "fdr_conventional",
            na_position="last",
        )["pathway"]
        .tolist()
    )

    display_order = [
        _shorten_label(pathway)
        for pathway in pathway_order
    ]

    fig = px.scatter(
        plot_data,
        x="source",
        y="display_name",
        color="classification",
        symbol="classification",
        category_orders={
            "source": PATHWAY_SOURCES,
            "display_name": display_order,
            "classification": [
                "Significant (BH-FDR < 0.05)",
                "Not significant (BH-FDR >= 0.05)",
            ],
        },
        color_discrete_map={
            "Significant (BH-FDR < 0.05)": "#1B7837",
            "Not significant (BH-FDR >= 0.05)": "#BDBDBD",
        },
        symbol_map={
            "Significant (BH-FDR < 0.05)": "diamond",
            "Not significant (BH-FDR >= 0.05)": "circle",
        },
        hover_name="pathway",
        title=title,
        labels={
            "source": "Analytical source",
            "display_name": "Pathway",
            "classification": "BH-FDR classification",
        },
    )

    fig.update_layout(
        template="plotly_white",
        width=1050,
        height=max(650, 30 * len(pathway_order) + 200),
        margin=dict(l=220, r=70, t=100, b=100),
        legend_title_text="Significance",
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=display_order,
        autorange="reversed",
        automargin=True,
    )

    return fig


def plot_pathway_fdr_comparison(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
    title: str = "Source-Specific Pathway FDR Comparison",
) -> go.Figure:
    """Compare conventional and network FDR values.

    Only pathways present in both analyses are plotted.
    The two FDR values are not averaged or combined.
    """

    comparison = _prepare_comparison(
        enrichment,
        network,
    )

    shared = comparison.loc[
        comparison["present_conventional"]
        & comparison["present_network"]
    ].copy()

    if shared.empty:
        raise ValueError(
            "No shared pathways are available for FDR comparison."
        )

    shared["display_name"] = (
        shared["pathway"].apply(_shorten_label)
    )

    shared["-log10 conventional FDR"] = -np.log10(
        shared["fdr_conventional"].clip(
            lower=np.finfo(float).tiny
        )
    )

    shared["-log10 network FDR"] = -np.log10(
        shared["fdr_network"].clip(
            lower=np.finfo(float).tiny
        )
    )

    fig = px.scatter(
        shared,
        x="-log10 conventional FDR",
        y="-log10 network FDR",
        color="significance_category",
        color_discrete_map=SIGNIFICANCE_COLORS,
        category_orders={
            "significance_category": SIGNIFICANCE_LABELS,
        },
        hover_name="pathway",
        hover_data={
            "fdr_conventional": ":.5g",
            "fdr_network": ":.5g",
            "fdr_difference_network_minus_conventional": ":.5g",
            "-log10 conventional FDR": ":.3f",
            "-log10 network FDR": ":.3f",
            "significance_category": True,
        },
        title=title,
        labels={
            "-log10 conventional FDR": (
                "-log10(conventional BH-FDR)"
            ),
            "-log10 network FDR": (
                "-log10(network BH-FDR)"
            ),
            "significance_category": "Significance agreement",
        },
    )

    threshold = -np.log10(0.05)

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="black",
        annotation_text="Network FDR = 0.05",
        annotation_position="top left",
    )

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="black",
        annotation_text="Conventional FDR = 0.05",
        annotation_position="top right",
    )

    fig.update_layout(
        template="plotly_white",
        width=1000,
        height=800,
        margin=dict(l=100, r=80, t=100, b=90),
        legend_title_text="Significance agreement",
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="lightgrey",
        zeroline=False,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="lightgrey",
        zeroline=False,
    )

    return fig


def plot_pathway_impact(
    enrichment: pd.DataFrame,
    top_n: Optional[int] = 20,
    title: str = "Conventional Pathway Enrichment Impact",
) -> go.Figure:
    """Plot pathway impact scores from conventional enrichment only."""

    required = {"pathway", "impact", "fdr"}

    missing = required - set(enrichment.columns)

    if missing:
        raise ValueError(
            "Conventional enrichment data is missing columns: "
            f"{sorted(missing)}"
        )

    if enrichment.empty:
        raise ValueError(
            "Cannot plot empty conventional enrichment data."
        )

    if top_n is not None:
        if not isinstance(top_n, int) or top_n <= 0:
            raise ValueError(
                "top_n must be a positive integer or None."
            )

    plot_data = enrichment.copy()

    plot_data["impact"] = pd.to_numeric(
        plot_data["impact"],
        errors="coerce",
    )

    plot_data["fdr"] = pd.to_numeric(
        plot_data["fdr"],
        errors="coerce",
    )

    plot_data = plot_data.dropna(
        subset=["pathway", "impact", "fdr"]
    ).copy()

    if plot_data.empty:
        raise ValueError(
            "No valid pathway impact scores are available."
        )

    if not np.isfinite(plot_data["impact"]).all():
        raise ValueError("Impact scores must be finite.")

    if not plot_data["fdr"].between(0, 1).all():
        raise ValueError("FDR values must be within [0, 1].")

    plot_data = plot_data.sort_values(
        "impact",
        ascending=False,
    )

    if top_n is not None:
        plot_data = plot_data.head(top_n)

    plot_data["display_name"] = (
        plot_data["pathway"].apply(_shorten_label)
    )

    plot_data["significance"] = np.where(
        plot_data["fdr"] < 0.05,
        "Significant (BH-FDR < 0.05)",
        "Not significant (BH-FDR >= 0.05)",
    )

    category_order = (
        plot_data["display_name"].tolist()
    )

    fig = px.bar(
        plot_data,
        x="impact",
        y="display_name",
        color="significance",
        orientation="h",
        hover_name="pathway",
        hover_data={
            "impact": ":.4f",
            "fdr": ":.5g",
            "significance": True,
        },
        color_discrete_map={
            "Significant (BH-FDR < 0.05)": "#1B7837",
            "Not significant (BH-FDR >= 0.05)": "#BDBDBD",
        },
        category_orders={
            "display_name": category_order,
        },
        title=title,
        labels={
            "impact": "Pathway impact",
            "display_name": "Pathway",
            "significance": "BH-FDR classification",
        },
    )

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=category_order,
        autorange="reversed",
        automargin=True,
    )

    fig.update_layout(
        template="plotly_white",
        width=1050,
        height=max(600, 32 * len(plot_data) + 200),
        margin=dict(l=220, r=70, t=90, b=80),
        legend_title_text="Significance",
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="lightgrey",
        zeroline=False,
    )

    return fig


def plot_pathway_overlap(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
    title: str = "Pathway Significance Agreement",
) -> go.Figure:
    """Show counts of shared and source-specific significant pathways."""

    comparison = _prepare_comparison(
        enrichment,
        network,
    )

    counts = (
        comparison["significance_category"]
        .value_counts()
        .reindex(SIGNIFICANCE_LABELS, fill_value=0)
        .rename_axis("Agreement category")
        .reset_index(name="Pathway count")
    )

    fig = px.bar(
        counts,
        x="Agreement category",
        y="Pathway count",
        color="Agreement category",
        color_discrete_map=SIGNIFICANCE_COLORS,
        category_orders={
            "Agreement category": SIGNIFICANCE_LABELS,
        },
        text="Pathway count",
        title=title,
        labels={
            "Agreement category": "Significance agreement",
            "Pathway count": "Number of pathways",
        },
    )

    fig.update_traces(
        textposition="outside",
    )

    fig.update_layout(
        template="plotly_white",
        width=1000,
        height=600,
        showlegend=False,
        margin=dict(l=80, r=70, t=100, b=150),
        xaxis_tickangle=-20,
    )

    fig.update_yaxes(
        rangemode="tozero",
        showgrid=True,
        gridcolor="lightgrey",
    )

    return fig


def _add_html_caption(
    html_path: Path,
    caption: str = PATHWAY_STATISTICAL_CAPTION,
) -> None:
    """Append a statistical note to an exported HTML figure."""

    html = html_path.read_text(encoding="utf-8")

    caption_html = f"""
    <div style="
        max-width: 1100px;
        margin: 12px auto 30px auto;
        padding: 0 20px;
        font-family: Arial, sans-serif;
        font-size: 13px;
        color: #444;
        line-height: 1.5;
        text-align: left;
    ">
        <strong>Statistical note:</strong> {caption}
    </div>
    """

    if "</body>" in html:
        html = html.replace(
            "</body>",
            caption_html + "\n</body>",
        )
    else:
        html += caption_html

    html_path.write_text(
        html,
        encoding="utf-8",
    )



def save_pathway_figures(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
    output_dir: str = "results/figures/pathway",
    top_n: Optional[int] = 20,
    export_png: bool = False,
) -> dict:
    """Generate and save all pathway-comparison figures.

    HTML is the default export format. PNG export requires a
    compatible Plotly image-export engine.
    """

    _validate_pathway_data(
        enrichment,
        network,
    )

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures = {
        "pathway_significance": plot_pathway_significance(
            enrichment,
            network,
        ),
        "pathway_fdr_comparison": plot_pathway_fdr_comparison(
            enrichment,
            network,
        ),
        "pathway_impact": plot_pathway_impact(
            enrichment,
            top_n=top_n,
        ),
        "pathway_overlap": plot_pathway_overlap(
            enrichment,
            network,
        ),
        "pathway_significance_vs_impact": (
            plot_pathway_significance_vs_impact(
                enrichment,
            )
        ),
    }

    saved_files = {}

    for name, fig in figures.items():
        html_file = output_path / f"{name}.html"

        fig.write_html(
            str(html_file),
            include_plotlyjs=True,
            full_html=True,
        )

        _add_html_caption(html_file)

        saved_files[f"{name}_html"] = str(html_file)

        if export_png:
            png_file = output_path / f"{name}.png"

            fig.write_image(
                str(png_file),
                width=fig.layout.width,
                height=fig.layout.height,
                scale=2,
            )

            saved_files[f"{name}_png"] = str(png_file)

    return saved_files



def plot_pathway_significance_vs_impact(
    enrichment: pd.DataFrame,
    title: str = "Pathway Significance vs. Impact",
) -> go.Figure:
    """
    Plot pathway impact against -log10(raw p-value).

    Uses conventional pathway enrichment results because
    these contain both raw p-values and pathway impact scores.

    Point color represents BH-FDR significance.
    """
    required = {
        "pathway",
        "raw_p",
        "fdr",
        "impact",
        "hits",
    }

    missing = required - set(enrichment.columns)

    if missing:
        raise ValueError(
            f"Enrichment results missing required columns: "
            f"{sorted(missing)}"
        )


    if enrichment.empty:
        raise ValueError("Enrichment results cannot be empty.")

    required = {
        "pathway",
        "raw_p",
        "fdr",
        "impact",
        "hits",
    }

    missing = required - set(enrichment.columns)

    if missing:
        raise ValueError(
            f"Enrichment results missing required columns: "
            f"{sorted(missing)}"
        )

    data = enrichment.copy()


    numeric_columns = ["raw_p", "fdr", "impact", "hits"]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

        if not np.isfinite(data[column]).all():
            raise ValueError(
                f"Column '{column}' contains invalid values."
            )

    if ((data["raw_p"] <= 0) | (data["raw_p"] > 1)).any():
        raise ValueError("Raw p-values must be in (0, 1].")

    if ((data["fdr"] < 0) | (data["fdr"] > 1)).any():
        raise ValueError("FDR values must be in [0, 1].")

    if (data["impact"] < 0).any():
        raise ValueError("Pathway impact cannot be negative.")

    if (data["hits"] < 0).any():
        raise ValueError("Pathway hits cannot be negative.")

    data["minus_log10_p"] = -np.log10(data["raw_p"])

    data["significance"] = np.where(
        data["fdr"] < 0.05,
        "FDR significant",
        "Not FDR significant",
    )


    fig = px.scatter(
        data,
        x="impact",
        y="minus_log10_p",
        color="fdr",
        color_continuous_scale="RdYlGn_r",
        range_color=(0, 0.05),
        hover_name="pathway",
        hover_data={
            "raw_p": ":.3e",
            "fdr": ":.3e",
            "impact": ":.4f",
            "hits": True,
            "minus_log10_p": ":.3f",
        },
        title=title,
        labels={
            "impact": "Pathway Impact",
            "minus_log10_p": "-log10(Raw p-value)",
            "fdr": "BH-FDR",
        },
    )

    fig.update_traces(
    marker=dict(
        size=13,
        opacity=0.90,
        line=dict(
            width=1.2,
            color="black",
        ),
    )
)
    threshold = -np.log10(0.05)

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="black",
        annotation_text="Raw p = 0.05",
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Pathway Impact",
        yaxis_title="-log10(Raw p-value)",
        legend_title="BH-FDR Significance",
        hovermode="closest",
    )

    return fig
