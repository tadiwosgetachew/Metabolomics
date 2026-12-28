"""Spearman correlation analysis of stable metabolite features."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .datasets import ComparisonDataset


def get_stable_metabolites(
    feature_frequency: pd.DataFrame,
    available_features,
    top_n: int = 12,
    min_frequency: float = 0.0,
) -> list[str]:
    """Select the most stable features available in a comparison dataset."""
    if not isinstance(feature_frequency, pd.DataFrame):
        raise TypeError("feature_frequency must be a DataFrame.")

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    if not 0 <= min_frequency <= 1:
        raise ValueError("min_frequency must be between 0 and 1.")

    required = {"feature", "selection_frequency"}
    missing = required.difference(feature_frequency.columns)

    if missing:
        raise ValueError(
            "Feature-frequency table is missing columns: "
            + ", ".join(sorted(missing))
        )

    available = set(available_features)

    ranked = feature_frequency.copy()
    ranked["selection_frequency"] = pd.to_numeric(
        ranked["selection_frequency"],
        errors="coerce",
    )

    ranked = ranked.dropna(
        subset=["feature", "selection_frequency"]
    )

    ranked = ranked.loc[
        ranked["selection_frequency"] >= min_frequency
    ]

    ranked = ranked.sort_values(
        ["selection_frequency", "feature"],
        ascending=[False, True],
    )

    return [
        feature
        for feature in ranked["feature"].astype(str)
        if feature in available
    ][:top_n]


def _save_correlation_heatmap(
    correlation: pd.DataFrame,
    output_dir: Path,
    stem: str,
    title: str,
) -> dict[str, Path]:
    """Save an annotated correlation heatmap as PNG and SVG."""
    n_features = len(correlation)

    if n_features == 0:
        return {}

    figure_size = max(7, min(16, 0.65 * n_features + 3))

    fig, ax = plt.subplots(
        figsize=(figure_size, figure_size)
    )

    values = correlation.to_numpy(dtype=float)
    masked_values = np.ma.masked_invalid(values)

    image = ax.imshow(
        masked_values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman correlation",
        fraction=0.046,
        pad=0.04,
    )

    labels = correlation.columns.astype(str).tolist()

    ax.set_xticks(range(n_features))
    ax.set_yticks(range(n_features))
    ax.set_xticklabels(
        labels,
        rotation=90,
        ha="center",
        fontsize=8,
    )
    ax.set_yticklabels(labels, fontsize=8)

    for row in range(n_features):
        for column in range(n_features):
            value = values[row, column]

            annotation = (
                "NA"
                if not np.isfinite(value)
                else f"{value:.2f}"
            )

            ax.text(
                column,
                row,
                annotation,
                ha="center",
                va="center",
                fontsize=7,
            )

    ax.set_title(title, pad=14)
    fig.tight_layout()

    paths = {}

    for extension in ("png", "svg"):
        path = output_dir / f"{stem}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        paths[extension] = path

    plt.close(fig)

    return paths


def export_spearman_correlations(
    dataset: ComparisonDataset,
    feature_frequency: pd.DataFrame,
    output_dir: str | Path,
    prefix: str,
    top_n: int = 12,
    min_frequency: float = 0.0,
) -> dict[str, Path]:
    """Export pooled and class-specific Spearman correlation analyses.

    Metabolites are selected using outer-fold feature-selection
    frequencies. Correlations are calculated on the supplied dataset
    and are exploratory, not independent validation.
    """
    if not isinstance(dataset, ComparisonDataset):
        raise TypeError("dataset must be a ComparisonDataset.")

    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string.")

    X = dataset.X.copy()
    y = dataset.y.copy()

    if not X.index.equals(y.index):
        raise ValueError("Dataset X and y indexes must match.")

    selected_features = get_stable_metabolites(
        feature_frequency=feature_frequency,
        available_features=X.columns,
        top_n=top_n,
        min_frequency=min_frequency,
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    if not selected_features:
        return {}

    paths: dict[str, Path] = {}

    groups = {
        "pooled": (
            X[selected_features],
            f"{dataset.comparison} — pooled samples",
        ),
        str(dataset.negative_group): (
            X.loc[y == 0, selected_features],
            f"{dataset.comparison} — {dataset.negative_group}",
        ),
        str(dataset.positive_group): (
            X.loc[y == 1, selected_features],
            f"{dataset.comparison} — {dataset.positive_group}",
        ),
    }

    for group_name, (group_data, title) in groups.items():
        if len(group_data) < 3:
            continue

        correlation = group_data.corr(method="spearman")

        stem = (
            f"{prefix}_spearman_"
            f"{group_name.lower().replace(' ', '_')}"
        )

        csv_path = destination / f"{stem}.csv"
        correlation.to_csv(csv_path)

        paths[f"{group_name}_correlation_csv"] = csv_path

        figure_paths = _save_correlation_heatmap(
            correlation=correlation,
            output_dir=destination,
            stem=stem,
            title=(
                f"{title} "
                f"(n={len(group_data)}, "
                f"metabolites={len(selected_features)})"
            ),
        )

        for extension, path in figure_paths.items():
            paths[f"{group_name}_correlation_{extension}"] = path

    return paths