
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_plsda
from metabolomics.visualization import save_plsda_figures


DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/plsda/visualizations")


def main():
    data = load_metabolomics_data(DATA_PATH)

    X = data["X"]
    groups = data["groups"]

    result = run_plsda(
        X,
        groups,
        n_components=2,
        scaling="standard",
        missing_strategy="mean",
    )

    paths = save_plsda_figures(
        result,
        groups,
        OUTPUT_DIR,
        top_n=20,
    )

    print("PLS-DA visualizations generated:")

    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
