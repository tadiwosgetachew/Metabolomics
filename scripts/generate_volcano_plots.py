"""Generate volcano plots from existing pairwise differential results."""

import argparse
from pathlib import Path

import pandas as pd

from metabolomics.visualization import plot_volcano


COMPARISONS = (
    ("C", "H", "c_vs_h"),
    ("C", "P", "c_vs_p"),
    ("H", "P", "h_vs_p"),
)


def main():
    """Generate volcano plots from saved differential-analysis CSVs."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate volcano plots from existing pairwise "
            "differential-analysis results."
        )
    )
    parser.add_argument("--c-vs-h", type=Path, required=True)
    parser.add_argument("--c-vs-p", type=Path, required=True)
    parser.add_argument("--h-vs-p", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--fold-change-threshold",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1.")

    if args.fold_change_threshold <= 0:
        parser.error("--fold-change-threshold must be positive.")

    input_files = {
        "c_vs_h": args.c_vs_h,
        "c_vs_p": args.c_vs_p,
        "h_vs_p": args.h_vs_p,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for group1, group2, key in COMPARISONS:
        input_path = input_files[key]

        if not input_path.is_file():
            raise FileNotFoundError(
                f"Differential results not found: {input_path}"
            )

        results = pd.read_csv(input_path)

        required_columns = {
            "metabolite",
            "group1",
            "group2",
            "pvalue_adj",
            "log2_fold_change",
            "significant",
        }
        missing = required_columns - set(results.columns)

        if missing:
            raise ValueError(
                f"{input_path} is missing required columns: "
                f"{sorted(missing)}"
            )

        observed_group1 = results["group1"].dropna().unique()
        observed_group2 = results["group2"].dropna().unique()

        if (
            len(observed_group1) != 1
            or len(observed_group2) != 1
            or observed_group1[0] != group1
            or observed_group2[0] != group2
        ):
            raise ValueError(
                f"Unexpected comparison labels in {input_path}. "
                f"Expected {group1} vs {group2}; found "
                f"{observed_group1.tolist()} vs "
                f"{observed_group2.tolist()}."
            )

        output_path = (
            args.output_dir
            / f"volcano_{group1}_vs_{group2}.html"
        )

        title = (
            f"Metabolomics Volcano Plot: "
            f"{group1} vs {group2}"
        )

        plot_volcano(
            results=results,
            output_path=output_path,
            alpha=args.alpha,
            fold_change_threshold=args.fold_change_threshold,
            title=title,
            show=False,
        )

        significant_count = int(
            results["significant"].astype(str).str.lower().eq("true").sum()
        )

        print(f"Comparison: {group1} vs {group2}")
        print(f"Input: {input_path}")
        print(f"Metabolites tested: {len(results)}")
        print(f"FDR-significant metabolites: {significant_count}")
        print(f"Plot saved: {output_path}")
        print("-" * 60)

    print("All volcano plots generated successfully.")


if __name__ == "__main__":
    main()
