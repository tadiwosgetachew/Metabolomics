
from pathlib import Path

import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)

# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "metabolomics_224_samples.xlsx"
)

PAIRWISE_DIR = ROOT / "results" / "pairwise_plsda"

OUTPUT_DIR = ROOT / "results" / "figures" / "heatmaps"

# Only comparisons with significant metabolites
COMPARISONS = {
    "C_vs_H": ("C", "H"),
    "C_vs_P": ("C", "P"),
}

VIP_THRESHOLD = 1.0
FDR_THRESHOLD = 0.05


# ---------------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("SIGNIFICANT METABOLITE HEATMAP GENERATION")
    print("=" * 65)

    # Load dataset
    print("\nLoading metabolomics dataset...")

    data = load_metabolomics_data(DATA_PATH)

    X = data["X"]
    groups = data["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Process each comparison
    for comparison, (group1, group2) in COMPARISONS.items():

        print("\n" + "=" * 65)
        print(f"COMPARISON: {comparison}")
        print(f"Groups: {group1} vs {group2}")
        print("=" * 65)

        # Locate integrated pairwise results
        integrated_path = (
            PAIRWISE_DIR
            / comparison
            / "integrated_results.csv"
        )

        if not integrated_path.exists():
            raise FileNotFoundError(
                f"Integrated results file not found:\n"
                f"{integrated_path}"
            )

        integrated = pd.read_csv(integrated_path)

        # Validate required columns
        required_columns = {
            "metabolite",
            "VIP",
            "pvalue_adj",
        }

        missing_columns = required_columns.difference(
            integrated.columns
        )

        if missing_columns:
            raise ValueError(
                f"Missing required columns in {integrated_path}: "
                f"{missing_columns}"
            )

        # Ensure numeric values
        integrated["VIP"] = pd.to_numeric(
            integrated["VIP"],
            errors="coerce",
        )

        integrated["pvalue_adj"] = pd.to_numeric(
            integrated["pvalue_adj"],
            errors="coerce",
        )

        # Apply original selection criterion
        significant = integrated.loc[
            (integrated["VIP"] > VIP_THRESHOLD)
            & (integrated["pvalue_adj"] < FDR_THRESHOLD)
        ].copy()

        significant = significant.dropna(
            subset=["metabolite", "VIP", "pvalue_adj"]
        )

        significant = significant.drop_duplicates(
            subset=["metabolite"]
        )

        # Sort by strongest statistical evidence
        significant = significant.sort_values(
            ["pvalue_adj", "VIP"],
            ascending=[True, False],
        )

        print(
            f"\nSignificant metabolites: {len(significant)}"
        )

        # Save selection table for reproducibility
        audit_path = (
            OUTPUT_DIR
            / f"significant_metabolites_{comparison}.csv"
        )

        significant.to_csv(
            audit_path,
            index=False,
        )

        print(f"Selection table saved: {audit_path}")

        # Skip empty selections
        if significant.empty:

            print(
                "No metabolites satisfy VIP > 1 "
                "and FDR < 0.05."
            )

            continue

        # Extract selected metabolite names
        metabolites = significant["metabolite"].tolist()

        # Validate metabolite availability
        missing_metabolites = [
            name
            for name in metabolites
            if name not in X.columns
        ]

        if missing_metabolites:
            raise ValueError(
                "Selected metabolites missing from abundance data: "
                f"{missing_metabolites}"
            )

        print("\nSelected metabolites:")

        for metabolite in metabolites:
            print(f"  - {metabolite}")

        # Prepare comparison-specific heatmap data
        heatmap_data = prepare_heatmap_data(
            X=X,
            groups=groups,
            metabolites=metabolites,
            group1=group1,
            group2=group2,
            transform="none",
            scaling="zscore",
        )

        print(
            "\nPrepared heatmap dimensions:",
            heatmap_data.values.shape,
        )

        # Generate clustered heatmap
        fig = plot_clustered_heatmap(
            heatmap_data,
            title=(
                f"Significant Metabolites — {comparison} "
                f"(VIP > 1, FDR < 0.05)"
            ),
            width=1500,
            height=1100,
        )

        # Save interactive HTML
        output_path = (
            OUTPUT_DIR
            / f"heatmap_significant_{comparison}.html"
        )

        save_clustered_heatmap(
            fig,
            output_path,
        )

        print(f"\nHeatmap saved: {output_path}")

    print("\n" + "=" * 65)
    print("SIGNIFICANT METABOLITE HEATMAPS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
