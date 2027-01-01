"""Generate heatmaps for significant metabolites from pairwise results."""

import argparse
from pathlib import Path

import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)


COMPARISONS = {
    "C_vs_H": ("C", "H"),
    "C_vs_P": ("C", "P"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate heatmaps from existing significant pairwise results."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pairwise-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group-column", required=True)
    parser.add_argument("--patient-id-column", required=True)
    parser.add_argument("--vip-threshold", type=float, default=1.0)
    parser.add_argument("--fdr-threshold", type=float, default=0.05)
    parser.add_argument("--transform", choices=["none", "log2"], default="none")
    parser.add_argument("--scaling", choices=["zscore", "none"], default="zscore")
    args = parser.parse_args()

    if args.vip_threshold < 0:
        parser.error("--vip-threshold must be non-negative.")
    if not 0 < args.fdr_threshold < 1:
        parser.error("--fdr-threshold must be between 0 and 1.")

    data = load_metabolomics_data(
        args.input,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
    )
    X = data["X"]
    groups = data["groups"]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")

    for comparison, (group1, group2) in COMPARISONS.items():
        integrated_path = (
            args.pairwise_dir / comparison / "integrated_results.csv"
        )
        if not integrated_path.is_file():
            raise FileNotFoundError(
                f"Integrated results not found: {integrated_path}"
            )

        integrated = pd.read_csv(integrated_path)
        required = {"metabolite", "VIP", "pvalue_adj"}
        missing = required - set(integrated.columns)
        if missing:
            raise ValueError(
                f"{integrated_path} is missing columns: {sorted(missing)}"
            )

        integrated["VIP"] = pd.to_numeric(
            integrated["VIP"], errors="coerce"
        )
        integrated["pvalue_adj"] = pd.to_numeric(
            integrated["pvalue_adj"], errors="coerce"
        )

        significant = integrated.loc[
            (integrated["VIP"] > args.vip_threshold)
            & (integrated["pvalue_adj"] < args.fdr_threshold)
        ].dropna(subset=["metabolite", "VIP", "pvalue_adj"])

        significant = significant.drop_duplicates(
            subset=["metabolite"]
        ).sort_values(
            ["pvalue_adj", "VIP"],
            ascending=[True, False],
        )

        audit_path = (
            args.output_dir / f"significant_metabolites_{comparison}.csv"
        )
        significant.to_csv(audit_path, index=False)

        print(
            f"{comparison}: {len(significant)} selected metabolites; "
            f"selection table: {audit_path}"
        )

        if significant.empty:
            print(f"No metabolites selected for {comparison}; skipping plot.")
            continue

        metabolites = significant["metabolite"].tolist()
        missing_metabolites = sorted(set(metabolites) - set(X.columns))
        if missing_metabolites:
            raise ValueError(
                f"Selected metabolites absent from abundance data: "
                f"{missing_metabolites}"
            )

        heatmap_data = prepare_heatmap_data(
            X=X,
            groups=groups,
            metabolites=metabolites,
            group1=group1,
            group2=group2,
            transform=args.transform,
            scaling=args.scaling,
        )

        fig = plot_clustered_heatmap(
            heatmap_data,
            title=(
                f"Significant Metabolites — {comparison} "
                f"(VIP > {args.vip_threshold}, "
                f"FDR < {args.fdr_threshold})"
            ),
            width=1500,
            height=1100,
        )

        output_path = (
            args.output_dir / f"heatmap_significant_{comparison}.html"
        )
        save_clustered_heatmap(fig, output_path)
        print(f"Heatmap saved: {output_path}")

    print("Significant metabolite heatmaps completed.")


if __name__ == "__main__":
    main()
