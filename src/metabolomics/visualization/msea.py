
"""Visualization functions for Metabolite Set Enrichment Analysis (MSEA)."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


MSEA_STATISTICAL_CAPTION = (
    "Statistical significance was assessed using Benjamini–Hochberg "
    "false discovery rate (BH-FDR) and Holm family-wise error rate "
    "correction, with adjusted p-values below 0.05 considered significant."
)

SIGNIFICANCE_ORDER = [
    "Significant by both BH-FDR and Holm",
    "Significant by BH-FDR only",
    "Significant by Holm only",
    "Not significant by either method",
]

SIGNIFICANCE_TITLE = "Multiple-testing significance"


def _validate_plot_data(df: pd.DataFrame) -> None:
    """Validate the required MSEA result columns."""

    required_columns = [
        "Metabolite Set",
        "hits",
        "expected",
        "Enrichment Ratio",
        "Raw p",
        "Holm p",
        "FDR",
        "Significant_FDR",
        "Significant_Holm",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "MSEA visualization data is missing required columns: "
            f"{missing}"
        )

    if df.empty:
        raise ValueError(
            "Cannot plot an empty MSEA result DataFrame."
        )


def _shorten_label(value: str, max_chars: int = 32) -> str:
    """Shorten long labels for display while preserving original names."""

    value = str(value)

    if len(value) <= max_chars:
        return value

    return value[:max_chars - 3].rstrip() + "..."


def _prepare_plot_data(
    df: pd.DataFrame,
    top_n: Optional[int] = 25,
    ranking: str = "FDR",
) -> pd.DataFrame:
    """Prepare MSEA data for visualization."""

    _validate_plot_data(df)

    allowed_rankings = [
        "FDR",
        "Holm p",
        "Raw p",
        "Enrichment Ratio",
    ]

    if ranking not in allowed_rankings:
        raise ValueError(
            f"ranking must be one of {allowed_rankings}."
        )

    plot_df = df.copy()

    numeric_columns = [
        "hits",
        "expected",
        "Enrichment Ratio",
        "Raw p",
        "Holm p",
        "FDR",
    ]

    for column in numeric_columns:
        plot_df[column] = pd.to_numeric(
            plot_df[column],
            errors="coerce",
        )

    plot_df = plot_df.dropna(
        subset=["Metabolite Set", ranking]
    ).copy()

    plot_df["Metabolite Set"] = (
        plot_df["Metabolite Set"].astype(str)
    )

    plot_df = plot_df.sort_values(
        ranking,
        ascending=True,
    ).reset_index(drop=True)

    if top_n is not None:
        if top_n <= 0:
            raise ValueError(
                "top_n must be a positive integer or None."
            )

        plot_df = plot_df.head(top_n).copy()

    plot_df["Display name"] = (
        plot_df["Metabolite Set"].apply(_shorten_label)
    )

    fdr_significant = (
        plot_df["Significant_FDR"].fillna(False).astype(bool)
    )

    holm_significant = (
        plot_df["Significant_Holm"].fillna(False).astype(bool)
    )

    conditions = [
        fdr_significant & holm_significant,
        fdr_significant & ~holm_significant,
        ~fdr_significant & holm_significant,
    ]

    plot_df["Significance"] = np.select(
        conditions,
        SIGNIFICANCE_ORDER[:3],
        default=SIGNIFICANCE_ORDER[3],
    )

    plot_df["Significance"] = pd.Categorical(
        plot_df["Significance"],
        categories=SIGNIFICANCE_ORDER,
        ordered=True,
    )

    # Avoid log10(0) when calculating adjusted p-value transformations.
    plot_df["-log10(FDR)"] = -np.log10(
        plot_df["FDR"].clip(
            lower=np.finfo(float).tiny
        )
    )

    plot_df["-log10(Holm)"] = -np.log10(
        plot_df["Holm p"].clip(
            lower=np.finfo(float).tiny
        )
    )

    plot_df["-log10(Raw p)"] = -np.log10(
        plot_df["Raw p"].clip(
            lower=np.finfo(float).tiny
        )
    )

    return plot_df


def _apply_y_axis_order(
    fig: go.Figure,
    category_order: list,
) -> None:
    """Place the first category at the top of the y-axis."""

    fig.update_yaxes(
        categoryorder="array",
        categoryarray=category_order,
        autorange="reversed",
        automargin=True,
    )



def plot_msea_enrichment(
    df: pd.DataFrame,
    title: str = "MSEA Enrichment Analysis",
    top_n: Optional[int] = 25,
    ranking: str = "FDR",
) -> go.Figure:
    """Plot MSEA enrichment using significance-based color and shape.

    Dot size represents the number of hits.
    Dot color and shape represent statistical significance.
    """

    plot_df = _prepare_plot_data(
        df,
        top_n=top_n,
        ranking=ranking,
    )

    category_order = (
        plot_df["Display name"].drop_duplicates().tolist()
    )

    fig = px.scatter(
        plot_df,
        x="Enrichment Ratio",
        y="Display name",
        color="Significance",
        symbol="Significance",
        size="hits",
        size_max=16,
        category_orders={
            "Display name": category_order,
            "Significance": SIGNIFICANCE_ORDER,
        },
        color_discrete_map={
            "Significant by both BH-FDR and Holm": "#1B7837",
            "Significant by BH-FDR only": "#5AAE61",
            "Significant by Holm only": "#D8B365",
            "Not significant by either method": "#BDBDBD",
        },
        symbol_map={
            "Significant by both BH-FDR and Holm": "diamond",
            "Significant by BH-FDR only": "circle",
            "Significant by Holm only": "diamond",
            "Not significant by either method": "circle",
        },
        hover_name="Metabolite Set",
        hover_data={
            "Display name": False,
            "hits": True,
            "expected": ":.4f",
            "Enrichment Ratio": ":.4f",
            "Raw p": ":.3e",
            "Holm p": ":.3e",
            "FDR": ":.3e",
            "Significance": True,
        },
        title=title,
        labels={
            "Enrichment Ratio": "Enrichment ratio",
            "Display name": "Metabolite set",
            "Significance": SIGNIFICANCE_TITLE,
        },
    )

    _apply_y_axis_order(fig, category_order)

    fig.update_layout(
        template="plotly_white",
        width=1150,
        height=max(650, 32 * len(plot_df) + 220),
        legend_title_text=SIGNIFICANCE_TITLE,
        margin=dict(
            l=180,
            r=60,
            t=90,
            b=80,
        ),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="lightgrey",
        zeroline=False,
    )

    return fig



def plot_msea_comparison(
    df_ch: pd.DataFrame,
    df_cp: pd.DataFrame,
    top_n: Optional[int] = 25,
) -> go.Figure:
    """Compare CRC vs Healthy and CRC vs Polyp MSEA results."""

    plot_ch = _prepare_plot_data(
        df_ch,
        top_n=top_n,
        ranking="FDR",
    )

    plot_cp = _prepare_plot_data(
        df_cp,
        top_n=top_n,
        ranking="FDR",
    )

    plot_ch["Comparison"] = "CRC vs Healthy"
    plot_cp["Comparison"] = "CRC vs Polyp"

    combined = pd.concat(
        [plot_ch, plot_cp],
        ignore_index=True,
    )

    category_order = (
        combined.groupby(
            "Display name",
            observed=True,
        )["FDR"]
        .min()
        .sort_values(ascending=True)
        .index.tolist()
    )

    fig = px.scatter(
        combined,
        x="Enrichment Ratio",
        y="Display name",
        color="Comparison",
        symbol="Significance",
        size="hits",
        size_max=16,
        facet_col="Comparison",
        category_orders={
            "Display name": category_order,
            "Comparison": [
                "CRC vs Healthy",
                "CRC vs Polyp",
            ],
            "Significance": SIGNIFICANCE_ORDER,
        },
        hover_name="Metabolite Set",
        hover_data={
            "Display name": False,
            "Comparison": True,
            "hits": True,
            "expected": ":.4f",
            "Enrichment Ratio": ":.4f",
            "Raw p": ":.3e",
            "Holm p": ":.3e",
            "FDR": ":.3e",
            "Significance": True,
        },
        title=(
            "MSEA Comparison: CRC vs Healthy "
            "and CRC vs Polyp"
        ),
        labels={
            "Enrichment Ratio": "Enrichment ratio",
            "Display name": "Metabolite set",
            "Comparison": "Comparison",
            "Significance": SIGNIFICANCE_TITLE,
        },
    )

    _apply_y_axis_order(fig, category_order)

    fig.update_layout(
        template="plotly_white",
        height=max(850, 32 * len(category_order) + 250),
        width=1450,
        legend_title_text="Comparison / significance",
        margin=dict(
            l=180,
            r=70,
            t=100,
            b=80,
        ),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="lightgrey",
        zeroline=False,
    )

    return fig


def plot_msea_adjusted_pvalues(
    df: pd.DataFrame,
    title: str = "MSEA Adjusted P-value Comparison",
) -> go.Figure:
    """Compare BH-FDR and Holm adjusted p-values."""

    plot_df = _prepare_plot_data(
        df,
        top_n=None,
        ranking="FDR",
    )

    threshold = -np.log10(0.05)

    fdr_significant = (
        plot_df["Significant_FDR"].fillna(False).astype(bool)
    )

    holm_significant = (
        plot_df["Significant_Holm"].fillna(False).astype(bool)
    )

    # Four distinct outcomes:
    # Both significant = blue
    # FDR only = red
    # Holm only = purple
    # Neither = grey

    conditions = [
        fdr_significant & holm_significant,
        fdr_significant & ~holm_significant,
        ~fdr_significant & holm_significant,
    ]

    adjusted_labels = [
        "Significant by both BH-FDR and Holm",
        "Significant by BH-FDR only",
        "Significant by Holm only",
    ]

    plot_df["Adjusted significance"] = np.select(
        conditions,
        adjusted_labels,
        default="Not significant by either method",
    )

    adjusted_order = [
        "Significant by both BH-FDR and Holm",
        "Significant by BH-FDR only",
        "Significant by Holm only",
        "Not significant by either method",
    ]

    adjusted_colors = {
        "Significant by both BH-FDR and Holm": "#2171B5",
        "Significant by BH-FDR only": "#D62728",
        "Significant by Holm only": "#9467BD",
        "Not significant by either method": "#BDBDBD",
    }

    fig = px.scatter(
        plot_df,
        x="-log10(FDR)",
        y="-log10(Holm)",
        color="Adjusted significance",
        category_orders={
            "Adjusted significance": adjusted_order,
        },
        color_discrete_map=adjusted_colors,
        hover_name="Metabolite Set",
        hover_data={
            "-log10(FDR)": ":.3f",
            "-log10(Holm)": ":.3f",
            "Raw p": ":.3e",
            "FDR": ":.3e",
            "Holm p": ":.3e",
            "hits": True,
            "expected": ":.4f",
            "Enrichment Ratio": ":.4f",
            "Adjusted significance": True,
        },
        title=title,
        labels={
            "-log10(FDR)": "-log10(BH-FDR adjusted p-value)",
            "-log10(Holm)": "-log10(Holm adjusted p-value)",
            "Adjusted significance": "Adjusted significance",
        },
    )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="black",
        annotation_text="Holm p = 0.05",
        annotation_position="top left",
    )

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="black",
        annotation_text="BH-FDR = 0.05",
        annotation_position="top right",
    )

    fig.update_layout(
        template="plotly_white",
        width=950,
        height=800,
        legend_title_text="Adjusted significance",
        margin=dict(
            l=100,
            r=80,
            t=100,
            b=90,
        ),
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


def _add_html_caption(
    html_path: Path,
    caption: str = MSEA_STATISTICAL_CAPTION,
) -> None:
    """Append the statistical caption below an exported HTML figure."""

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


def save_msea_figures(
    df_ch: pd.DataFrame,
    df_cp: pd.DataFrame,
    output_dir: str = "results/figures/msea",
    top_n: Optional[int] = 25,
    export_png: bool = True,
) -> dict:
    """Generate and save all MSEA figures."""

    _validate_plot_data(df_ch)
    _validate_plot_data(df_cp)

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures = {
        "msea_crc_vs_healthy": plot_msea_enrichment(
            df_ch,
            title="MSEA Enrichment: CRC vs Healthy",
            top_n=top_n,
        ),
        "msea_crc_vs_polyp": plot_msea_enrichment(
            df_cp,
            title="MSEA Enrichment: CRC vs Polyp",
            top_n=top_n,
        ),
        "msea_comparison": plot_msea_comparison(
            df_ch,
            df_cp,
            top_n=top_n,
        ),
        "msea_adjusted_pvalues_crc_vs_healthy": (
            plot_msea_adjusted_pvalues(
                df_ch,
                title="Adjusted P-values: CRC vs Healthy",
            )
        ),
        "msea_adjusted_pvalues_crc_vs_polyp": (
            plot_msea_adjusted_pvalues(
                df_cp,
                title="Adjusted P-values: CRC vs Polyp",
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
