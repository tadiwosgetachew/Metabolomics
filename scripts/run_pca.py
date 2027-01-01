"""Run the legacy-compatible two-component PCA workflow."""
import argparse
import json
from pathlib import Path


from metabolomics.data import (
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    load_metabolomics_data,
)
from metabolomics.exploratory import run_pca, summarize_pca


def main():
    parser = argparse.ArgumentParser(
        description="Run the metabolomics PCA workflow."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--group-column",
        default=GROUP_COLUMN,
    )
    parser.add_argument(
        "--patient-id-column",
        default=PATIENT_ID_COLUMN,
    )

    parser.add_argument("--scores-output", type=Path, required=True)
    parser.add_argument("--loadings-output", type=Path, required=True)
    parser.add_argument("--variance-output", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, required=True)

    args = parser.parse_args()

    for output_path in (
        args.scores_output,
        args.loadings_output,
        args.variance_output,
        args.config_output,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_metabolomics_data(
        args.input,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
   )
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
    scores.insert(
        0,
        args.group_column,
        groups.reindex(scores.index),
    )
    scores.index.name = "sample_id"
    scores.to_csv(args.scores_output, index=True)

    loadings = result.loadings.copy()
    loadings.to_csv(args.loadings_output, index=True)

    variance = summarize_pca(result)
    variance.to_csv(args.variance_output, index=False)

    config = {
        "input_file": str(args.input),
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
    args.config_output.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nExplained variance")
    print("------------------")
    print(variance.to_string(index=False))
    print(
        "\nPC1 + PC2 cumulative variance: "
        f"{config['explained_variance_pc1_pc2_percent']:.2f}%"
    )
    print(f"Excluded constant metabolites: {result.excluded_features}")
    print(f"\nPCA scores saved to: {args.scores_output}")
    print(f"PCA loadings saved to: {args.loadings_output}")
    print(f"PCA variance saved to: {args.variance_output}")
    print(f"PCA configuration saved to: {args.config_output}")


if __name__ == "__main__":
    main()
