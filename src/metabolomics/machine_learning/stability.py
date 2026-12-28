"""Feature-selection stability analysis for metabolomics ML."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .nested_cv import NestedCVResult


def build_stability_table(result: NestedCVResult) -> pd.DataFrame:
    """Return ranked outer-fold feature-selection frequencies."""
    if not isinstance(result, NestedCVResult):
        raise TypeError("result must be a NestedCVResult.")

    table = result.feature_frequency.copy()

    required = {"feature", "selected_folds", "selection_frequency"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            "Feature-frequency table is missing columns: "
            + ", ".join(sorted(missing))
        )

    if table.empty:
        return pd.DataFrame(
            columns=[
                "feature",
                "selected_folds",
                "total_outer_folds",
                "selection_frequency",
                "stability_percent",
            ]
        )

    total_folds = result.n_outer_folds

    if total_folds < 1:
        raise ValueError("The result contains no outer folds.")

    table["total_outer_folds"] = total_folds
    table["stability_percent"] = (
        table["selection_frequency"] * 100
    )

    return (
        table.sort_values(
            ["selection_frequency", "feature"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )


def print_top_stable_features(
    stability: pd.DataFrame,
    top_n: int = 12,
) -> None:
    """Print the most frequently selected metabolites."""
    if not isinstance(stability, pd.DataFrame):
        raise TypeError("stability must be a pandas DataFrame.")

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    if stability.empty:
        print("No metabolites were selected.")
        return

    required = {"feature", "selection_frequency"}
    missing = required.difference(stability.columns)
    if missing:
        raise ValueError(
            "Stability table is missing columns: "
            + ", ".join(sorted(missing))
        )

    for _, row in stability.head(top_n).iterrows():
        print(
            f"{row['feature']}: "
            f"{row['selection_frequency']:.2f}"
        )


def export_stability_report(
    result: NestedCVResult,
    output_dir: str | Path,
    prefix: str,
    top_n: int = 30,
) -> dict[str, Path]:
    """Export ranked feature stability as CSV, PNG and SVG."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string.")

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    stability = build_stability_table(result)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    csv_path = destination / f"{prefix}_feature_stability.csv"
    stability.to_csv(csv_path, index=False)
    paths["stability_csv"] = csv_path

    if stability.empty:
        return paths

    plot_data = (
        stability.head(top_n)
        .sort_values("selection_frequency", ascending=True)
    )

    fig, ax = plt.subplots(
        figsize=(10, max(4, 0.35 * len(plot_data)))
    )

    ax.barh(
        plot_data["feature"].astype(str),
        plot_data["selection_frequency"],
    )

    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Outer-fold selection frequency")
    ax.set_ylabel("Metabolite")
    ax.set_title(
        f"{prefix} — feature-selection stability"
    )

    fig.tight_layout()

    for extension in ("png", "svg"):
        path = destination / (
            f"{prefix}_feature_stability.{extension}"
        )
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )
        paths[f"stability_{extension}"] = path

    plt.close(fig)

    return paths