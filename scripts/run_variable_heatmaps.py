
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
OUTPUT_DIR = ROOT / "results" / "figures" / "heatmaps"


def main():
    print("Loading metabolomics dataset...")

    data = load_metabolomics_data(DATA_PATH)
    X = data["X"]
    groups = data["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Available metabolites: {X.shape[1]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for top_n in (30, 50):
        print(f"\nPreparing top {top_n} variable metabolites...")

        heatmap_data = prepare_heatmap_data(
            X=X,
            groups=groups,
            top_n=top_n,
            transform="none",
            scaling="zscore",
        )

        print("Prepared shape:", heatmap_data.values.shape)
        print("Selection method:", heatmap_data.selection_method)

        fig = plot_clustered_heatmap(
            heatmap_data,
            title=(
                f"Top {top_n} Most Variable Metabolites "
                f"— 224 Samples"
            ),
            width=1500,
            height=1100,
        )

        output_path = OUTPUT_DIR / f"heatmap_top_{top_n}_variable.html"

        save_clustered_heatmap(fig, output_path)

        print(f"Saved: {output_path}")

    print("\nVARIABLE METABOLITE HEATMAPS COMPLETED")


if __name__ == "__main__":
    main()

from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.heatmap import prepare_heatmap_data
from metabolomics.visualization.heatmap import (
    plot_clustered_heatmap,
    save_clustered_heatmap,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
OUTPUT_DIR = ROOT / "results" / "figures" / "heatmaps"


def main():
    print("Loading metabolomics dataset...")

    data = load_metabolomics_data(DATA_PATH)
    X = data["X"]
    groups = data["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Available metabolites: {X.shape[1]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for top_n in (30, 50):
        print(f"\nPreparing top {top_n} variable metabolites...")

        heatmap_data = prepare_heatmap_data(
            X=X,
            groups=groups,
            top_n=top_n,
            transform="none",
            scaling="zscore",
        )

        print("Prepared shape:", heatmap_data.values.shape)
        print("Selection method:", heatmap_data.selection_method)

        fig = plot_clustered_heatmap(
            heatmap_data,
            title=(
                f"Top {top_n} Most Variable Metabolites "
                f"— 224 Samples"
            ),
            width=1500,
            height=1100,
        )

        output_path = OUTPUT_DIR / f"heatmap_top_{top_n}_variable.html"

        save_clustered_heatmap(fig, output_path)

        print(f"Saved: {output_path}")

    print("\nVARIABLE METABOLITE HEATMAPS COMPLETED")


if __name__ == "__main__":
    main()
