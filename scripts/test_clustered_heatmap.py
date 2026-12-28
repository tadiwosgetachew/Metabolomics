
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "metabolomics_224_samples.xlsx"
)

OUTPUT_DIR = ROOT / "results" / "figures" / "heatmaps"


def main():
    print("Loading metabolomics dataset...")

    data = load_metabolomics_data(DATA_PATH)

    X = data["X"]
    groups = data["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")

    print("\nPreparing heatmap data...")

    heatmap_data = prepare_heatmap_data(
        X=X,
        groups=groups,
        scaling="zscore",
    )

    print("Prepared:", heatmap_data.values.shape)

    print("\nGenerating clustered heatmap...")

    fig = plot_clustered_heatmap(
        heatmap_data,
        title="Full Metabolomics Heatmap — 224 Samples × 113 Metabolites",
        width=1500,
        height=1100,
    )

    output_path = OUTPUT_DIR / "heatmap_all_113.html"

    save_clustered_heatmap(fig, output_path)

    print("\nHEATMAP GENERATED SUCCESSFULLY")
    print("Samples:", heatmap_data.values.shape[0])
    print("Metabolites:", heatmap_data.values.shape[1])
    print("Output:", output_path)


if __name__ == "__main__":
    main()
