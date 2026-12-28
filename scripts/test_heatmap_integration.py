
from pathlib import Path

import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
PAIRWISE_DIR = ROOT / "results" / "pairwise_plsda"
OUTPUT_DIR = ROOT / "results" / "figures" / "heatmaps"

COMPARISONS = {
    "C_vs_H": ("C", "H", 15),
    "C_vs_P": ("C", "P", 20),
}


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"PASS: {message}")


def main():
    print("\nHEATMAP INTEGRATION TEST")
    print("=" * 60)

    data = load_metabolomics_data(DATA_PATH)
    X = data["X"]
    groups = data["groups"]

    check(X.shape == (224, 113), "Dataset dimensions are 224 × 113")

    # Test Top 30 and Top 50
    for top_n in (30, 50):
        result = prepare_heatmap_data(
            X=X,
            groups=groups,
            top_n=top_n,
            scaling="zscore",
        )

        check(
            result.values.shape == (224, top_n),
            f"Top {top_n} selection dimensions",
        )

    # Test significant pairwise heatmaps
    for comparison, (group1, group2, expected_count) in COMPARISONS.items():

        integrated_path = (
            PAIRWISE_DIR / comparison / "integrated_results.csv"
        )

        integrated = pd.read_csv(integrated_path)

        selected = integrated.loc[
            (integrated["VIP"] > 1)
            & (integrated["pvalue_adj"] < 0.05)
        ]

        metabolites = selected["metabolite"].drop_duplicates().tolist()

        check(
            len(metabolites) == expected_count,
            f"{comparison}: {expected_count} significant metabolites",
        )

        heatmap_data = prepare_heatmap_data(
            X=X,
            groups=groups,
            metabolites=metabolites,
            group1=group1,
            group2=group2,
            scaling="zscore",
        )

        expected_samples = (groups == group1).sum() + (
            groups == group2
        ).sum()

        check(
            heatmap_data.values.shape
            == (expected_samples, expected_count),
            f"{comparison}: correct sample and metabolite dimensions",
        )

        fig = plot_clustered_heatmap(
            heatmap_data,
            title=f"Integration test: {comparison}",
        )

        output_path = (
            OUTPUT_DIR / f"integration_test_{comparison}.html"
        )

        save_clustered_heatmap(fig, output_path)

        check(
            output_path.exists() and output_path.stat().st_size > 0,
            f"{comparison}: interactive HTML export",
        )

    print("\n" + "=" * 60)
    print("ALL HEATMAP INTEGRATION CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
