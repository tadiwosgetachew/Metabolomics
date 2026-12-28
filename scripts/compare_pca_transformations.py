"""Compare four exploratory PCA preprocessing configurations."""

from pathlib import Path

import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_pca


DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/pca/comparison")

CONFIGURATIONS = {
    "raw_standard": {"transform": "none", "scaling": "standard"},
    "log2_standard": {"transform": "log2", "scaling": "standard"},
    "raw_pareto": {"transform": "none", "scaling": "pareto"},
    "log2_pareto": {"transform": "log2", "scaling": "pareto"},
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_metabolomics_data(DATA_PATH)
    X = dataset["X"]

    rows = []
    for name, settings in CONFIGURATIONS.items():
        result = run_pca(
            X,
            n_components=5,
            missing_strategy="mean",
            random_state=42,
            **settings,
        )

        variance = result.explained_variance
        rows.append(
            {
                "configuration": name,
                "transform": settings["transform"],
                "scaling": settings["scaling"],
                "PC1_percent": variance.loc[0, "explained_variance_ratio"] * 100,
                "PC2_percent": variance.loc[1, "explained_variance_ratio"] * 100,
                "PC1_PC2_percent": (
                    variance.loc[:1, "explained_variance_ratio"].sum() * 100
                ),
                "PC1_PC5_percent": (
                    variance["explained_variance_ratio"].sum() * 100
                ),
                "features_used": result.transformed_data.shape[1],
            }
        )

        result.scores.to_csv(OUTPUT_DIR / f"{name}_scores.csv")
        result.loadings.to_csv(OUTPUT_DIR / f"{name}_loadings.csv")
        variance.to_csv(
            OUTPUT_DIR / f"{name}_explained_variance.csv", index=False
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nComparison outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
"""Compare four exploratory PCA preprocessing configurations."""

from pathlib import Path

import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_pca


DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/pca/comparison")

CONFIGURATIONS = {
    "raw_standard": {"transform": "none", "scaling": "standard"},
    "log2_standard": {"transform": "log2", "scaling": "standard"},
    "raw_pareto": {"transform": "none", "scaling": "pareto"},
    "log2_pareto": {"transform": "log2", "scaling": "pareto"},
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_metabolomics_data(DATA_PATH)
    X = dataset["X"]

    rows = []
    for name, settings in CONFIGURATIONS.items():
        result = run_pca(
            X,
            n_components=5,
            missing_strategy="mean",
            random_state=42,
            **settings,
        )

        variance = result.explained_variance
        rows.append(
            {
                "configuration": name,
                "transform": settings["transform"],
                "scaling": settings["scaling"],
                "PC1_percent": variance.loc[0, "explained_variance_ratio"] * 100,
                "PC2_percent": variance.loc[1, "explained_variance_ratio"] * 100,
                "PC1_PC2_percent": (
                    variance.loc[:1, "explained_variance_ratio"].sum() * 100
                ),
                "PC1_PC5_percent": (
                    variance["explained_variance_ratio"].sum() * 100
                ),
                "features_used": result.transformed_data.shape[1],
            }
        )

        result.scores.to_csv(OUTPUT_DIR / f"{name}_scores.csv")
        result.loadings.to_csv(OUTPUT_DIR / f"{name}_loadings.csv")
        variance.to_csv(
            OUTPUT_DIR / f"{name}_explained_variance.csv", index=False
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nComparison outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
