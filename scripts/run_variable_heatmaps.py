"""Generate clustered heatmaps for the most variable metabolites."""

import argparse
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)


def parse_top_n(value):
    try:
        values = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Top-N values must be comma-separated positive integers."
        ) from exc

    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError(
            "Top-N values must be positive integers."
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(
            "Top-N values must not contain duplicates."
        )
    return values


def main():
    parser = argparse.ArgumentParser(
        description="Generate heatmaps for the most variable metabolites."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group-column", required=True)
    parser.add_argument("--patient-id-column", required=True)
    parser.add_argument("--top-n", type=parse_top_n, default=(30, 50))
    parser.add_argument("--transform", choices=["none", "log2"], default="none")
    parser.add_argument("--scaling", choices=["zscore", "none"], default="zscore")
    args = parser.parse_args()

    data = load_metabolomics_data(
        args.input,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
    )
    X = data["X"]
    groups = data["groups"]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Samples: {X.shape[0]}")
    print(f"Available metabolites: {X.shape[1]}")

    for top_n in args.top_n:
        if top_n > X.shape[1]:
            raise ValueError(
                f"Requested top_n={top_n}, but only {X.shape[1]} "
                "metabolites are available."
            )

        heatmap_data = prepare_heatmap_data(
            X=X,
            groups=groups,
            top_n=top_n,
            transform=args.transform,
            scaling=args.scaling,
        )

        fig = plot_clustered_heatmap(
            heatmap_data,
            title=f"Top {top_n} Most Variable Metabolites",
            width=1500,
            height=1100,
        )

        output_path = (
            args.output_dir / f"heatmap_top_{top_n}_variable.html"
        )
        save_clustered_heatmap(fig, output_path)

        print(
            f"Saved: {output_path}; "
            f"shape={heatmap_data.values.shape}"
        )

    print("Variable metabolite heatmaps completed.")


if __name__ == "__main__":
    main()
