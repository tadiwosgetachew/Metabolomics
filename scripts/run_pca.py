"""Run the legacy-compatible two-component PCA workflow."""

import json
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_pca, summarize_pca


DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/pca")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_metabolomics_data(DATA_PATH)
    X = dataset["X"]
    groups = dataset["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")
    print(f"Groups:\n{groups.value_counts().sort_index()}")

    # Reproduce notebook sequence:
    # mean imputation -> no abundance transformation -> StandardScaler -> PCA.
    result = run_pca(
        X,
        n_components=2,
        transform="none",
        scaling="standard",
        missing_strategy="mean",
        random_state=42,
    )

    scores = result.scores.copy()
    scores.insert(0, "Groups", groups.reindex(scores.index))
    scores.index.name = "sample_id"
    scores.to_csv(OUTPUT_DIR / "pca_scores.csv", index=True)

    loadings = result.loadings.copy()
    loadings.to_csv(OUTPUT_DIR / "pca_loadings.csv", index=True)

    variance = summarize_pca(result)
    variance.to_csv(
        OUTPUT_DIR / "pca_explained_variance.csv", index=False
    )

    config = {
        "input_file": str(DATA_PATH),
        "n_samples": int(X.shape[0]),
        "n_metabolites_input": int(X.shape[1]),
        "n_metabolites_used": int(result.transformed_data.shape[1]),
        "n_components": 2,
        "transform": result.transform,
        "scaling": result.scaling,
        "missing_strategy": result.missing_strategy,
        "excluded_constant_features": result.excluded_features,
        "groups": {
            str(group): int(count)
            for group, count in groups.value_counts().sort_index().items()
        },
        "explained_variance_pc1_pc2_percent": float(
            variance["explained_variance_ratio"].sum() * 100
        ),
    }
    (OUTPUT_DIR / "pca_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("\nExplained variance")
    print("------------------")
    print(variance.to_string(index=False))
    print(
        "\nPC1 + PC2 cumulative variance: "
        f"{config['explained_variance_pc1_pc2_percent']:.2f}%"
    )
    print(f"Excluded constant metabolites: {result.excluded_features}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
"""Run the legacy-compatible two-component PCA workflow."""

import json
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_pca, summarize_pca


DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/pca")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_metabolomics_data(DATA_PATH)
    X = dataset["X"]
    groups = dataset["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")
    print(f"Groups:\n{groups.value_counts().sort_index()}")

    # Reproduce notebook sequence:
    # mean imputation -> no abundance transformation -> StandardScaler -> PCA.
    result = run_pca(
        X,
        n_components=2,
        transform="none",
        scaling="standard",
        missing_strategy="mean",
        random_state=42,
    )

    scores = result.scores.copy()
    scores.insert(0, "Groups", groups.reindex(scores.index))
    scores.index.name = "sample_id"
    scores.to_csv(OUTPUT_DIR / "pca_scores.csv", index=True)

    loadings = result.loadings.copy()
    loadings.to_csv(OUTPUT_DIR / "pca_loadings.csv", index=True)

    variance = summarize_pca(result)
    variance.to_csv(
        OUTPUT_DIR / "pca_explained_variance.csv", index=False
    )

    config = {
        "input_file": str(DATA_PATH),
        "n_samples": int(X.shape[0]),
        "n_metabolites_input": int(X.shape[1]),
        "n_metabolites_used": int(result.transformed_data.shape[1]),
        "n_components": 2,
        "transform": result.transform,
        "scaling": result.scaling,
        "missing_strategy": result.missing_strategy,
        "excluded_constant_features": result.excluded_features,
        "groups": {
            str(group): int(count)
            for group, count in groups.value_counts().sort_index().items()
        },
        "explained_variance_pc1_pc2_percent": float(
            variance["explained_variance_ratio"].sum() * 100
        ),
    }
    (OUTPUT_DIR / "pca_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("\nExplained variance")
    print("------------------")
    print(variance.to_string(index=False))
    print(
        "\nPC1 + PC2 cumulative variance: "
        f"{config['explained_variance_pc1_pc2_percent']:.2f}%"
    )
    print(f"Excluded constant metabolites: {result.excluded_features}")
    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
