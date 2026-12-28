
"""
Interactive volcano plots for metabolomics differential analysis.

Features:
- Five biologically/statistically meaningful categories.
- Strong and modest upregulation/downregulation distinguished by color.
- Metabolite names displayed only on hover.
- Interactive Plotly visualization.
- FDR-adjusted p-value threshold.
- Log2 fold-change thresholds.
- Standalone HTML export.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


REQUIRED_COLUMNS = {
    "metabolite",
    "pvalue_adj",
    "log2_fold_change",
}


CATEGORY_COLORS = {
    "Strongly upregulated": "#B91C1C",
    "Modestly upregulated": "#FCA5A5",
    "Strongly downregulated": "#1D4ED8",
    "Modestly downregulated": "#93C5FD",
    "FDR significant, zero effect": "#A855F7",
    "Not significant": "#9CA3AF",
}


CATEGORY_ORDER = [
    "Strongly upregulated",
    "Modestly upregulated",
    "Strongly downregulated",
    "Modestly downregulated",
    "FDR significant, zero effect",
    "Not significant",
]


def plot_volcano(
    results: pd.DataFrame,
    output_path=None,
    alpha: float = 0.05,
    fold_change_threshold: float = 1.0,
    title: str | None = None,
    width: int = 1000,
    height: int = 750,
    show: bool = False,
):
    """
    Generate an interactive volcano plot.

    Categories:
    1. Strongly upregulated:
       FDR < alpha and log2FC >= threshold.

    2. Modestly upregulated:
       FDR < alpha and 0 < log2FC < threshold.

    3. Strongly downregulated:
       FDR < alpha and log2FC <= -threshold.

    4. Modestly downregulated:
       FDR < alpha and -threshold < log2FC < 0.

    5. FDR significant, zero effect:
       FDR < alpha and log2FC == 0.

    6. Not significant:
       FDR >= alpha.

    Metabolite names are displayed only on hover.

    Returns
    -------
    plotly.graph_objects.Figure
    """

    if not isinstance(results, pd.DataFrame):
        raise TypeError(
            "results must be a pandas DataFrame."
        )

    missing = REQUIRED_COLUMNS - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not 0 < alpha < 1:
        raise ValueError(
            "alpha must be between 0 and 1."
        )

    if fold_change_threshold <= 0:
        raise ValueError(
            "fold_change_threshold must be positive."
        )

    df = results.copy()

    df["pvalue_adj"] = pd.to_numeric(
        df["pvalue_adj"],
        errors="coerce",
    )

    df["log2_fold_change"] = pd.to_numeric(
        df["log2_fold_change"],
        errors="coerce",
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna(
        subset=[
            "metabolite",
            "pvalue_adj",
            "log2_fold_change",
        ]
    ).copy()

    if df.empty:
        raise ValueError(
            "No valid metabolite results available for plotting."
        )

    if (
        (df["pvalue_adj"] < 0)
        | (df["pvalue_adj"] > 1)
    ).any():
        raise ValueError(
            "Adjusted p-values must be between 0 and 1."
        )

    # Calculate -log10 adjusted p-value.
    df["neg_log10_padj"] = -np.log10(
        df["pvalue_adj"].clip(
            lower=np.finfo(float).tiny
        )
    )

    # Statistical significance.
    fdr_significant = (
        df["pvalue_adj"] < alpha
    )

    log2fc = df["log2_fold_change"]

    # Direction and effect-size classification.
    strong_up = (
        fdr_significant
        & (log2fc >= fold_change_threshold)
    )

    modest_up = (
        fdr_significant
        & (log2fc > 0)
        & (log2fc < fold_change_threshold)
    )

    strong_down = (
        fdr_significant
        & (log2fc <= -fold_change_threshold)
    )

    modest_down = (
        fdr_significant
        & (log2fc < 0)
        & (log2fc > -fold_change_threshold)
    )

    zero_effect = (
        fdr_significant
        & (log2fc == 0)
    )

    # Assign categories.
    df["category"] = np.select(
        [
            strong_up,
            modest_up,
            strong_down,
            modest_down,
            zero_effect,
        ],
        [
            "Strongly upregulated",
            "Modestly upregulated",
            "Strongly downregulated",
            "Modestly downregulated",
            "FDR significant, zero effect",
        ],
        default="Not significant",
    )

    fig = go.Figure()

    # Add each category as a separate interactive trace.
    for category in CATEGORY_ORDER:

        subset = df[
            df["category"] == category
        ]

        if subset.empty:
            continue

        custom_data = np.column_stack([
            subset["pvalue"].to_numpy()
            if "pvalue" in subset.columns
            else np.full(len(subset), np.nan),

            subset["mean_group1"].to_numpy()
            if "mean_group1" in subset.columns
            else np.full(len(subset), np.nan),

            subset["mean_group2"].to_numpy()
            if "mean_group2" in subset.columns
            else np.full(len(subset), np.nan),

            subset["pvalue_adj"].to_numpy(),
        ])

        fig.add_trace(
            go.Scatter(
                x=subset["log2_fold_change"],
                y=subset["neg_log10_padj"],
                mode="markers",
                name=category,
                marker={
                    "color": CATEGORY_COLORS[category],
                    "size": 9,
                    "opacity": 0.85,
                    "line": {
                        "width": 0.5,
                        "color": "white",
                    },
                },
                text=subset["metabolite"],
                customdata=custom_data,
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Log2 fold change: %{x:.3f}<br>"
                    "-Log10 adjusted p-value: %{y:.3f}<br>"
                    "Adjusted p-value: %{customdata[3]:.4g}<br>"
                    "Raw p-value: %{customdata[0]:.4g}<br>"
                    "Group 1 mean: %{customdata[1]:.4g}<br>"
                    "Group 2 mean: %{customdata[2]:.4g}"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    # Horizontal FDR significance threshold.
    fig.add_hline(
        y=-np.log10(alpha),
        line_dash="dash",
        line_color="black",
        annotation_text=f"FDR = {alpha}",
        annotation_position="top left",
    )

    # Vertical effect-size thresholds.
    fig.add_vline(
        x=fold_change_threshold,
        line_dash="dash",
        line_color="black",
    )

    fig.add_vline(
        x=-fold_change_threshold,
        line_dash="dash",
        line_color="black",
    )

    # Determine title.
    if title is None:

        if {"group1", "group2"}.issubset(df.columns):

            group1 = df["group1"].iloc[0]
            group2 = df["group2"].iloc[0]

            title = (
                f"Volcano Plot: {group1} vs {group2}"
            )

        else:
            title = "Metabolomics Volcano Plot"

    # Layout.
    fig.update_layout(
        title={
            "text": title,
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis_title="Log2 Fold Change",
        yaxis_title="-Log10 Adjusted P-value",
        width=width,
        height=height,
        template="plotly_white",
        hovermode="closest",
        legend_title="Metabolite classification",
        font={
            "family": "Arial",
            "size": 13,
        },
    )

    fig.update_xaxes(
        zeroline=True,
        zerolinewidth=1,
        zerolinecolor="black",
    )

    fig.update_yaxes(
        zeroline=True,
        zerolinewidth=1,
        zerolinecolor="black",
    )

    # Export standalone interactive HTML.
    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.write_html(
            str(output_path),
            include_plotlyjs=True,
            full_html=True,
        )

        print(
            f"Interactive volcano plot saved: {output_path}"
        )

    if show:
        fig.show()

    return fig
