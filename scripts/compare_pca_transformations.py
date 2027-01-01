
"""Compare four exploratory PCA preprocessing configurations."""

import argparse
from pathlib import Path
import json
import pandas as pd

from metabolomics.data import (
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    load_metabolomics_data,
)
from metabolomics.exploratory import run_pca


CONFIGURATIONS = {
    "raw_standard": {"transform": "none", "scaling": "standard"},
    "log2_standard": {"transform": "log2", "scaling": "standard"},
    "raw_pareto": {"transform": "none", "scaling": "pareto"},
    "log2_pareto": {"transform": "log2", "scaling": "pareto"},
}


def main():
    parser = argparse.ArgumentParser(
        description="Compare PCA preprocessing configurations."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the processed metabolomics dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--group-column", default=GROUP_COLUMN)
    parser.add_argument(
        "--patient-id-column",
        default=PATIENT_ID_COLUMN,
    )

    args = parser.parse_args()
    input_path = args.input
    output_dir = args.output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "input_dataset": str(input_path),
        "output_directory": str(output_dir),
        "analysis": "exploratory_pca_preprocessing_comparison",
        "configurations": CONFIGURATIONS,
        "n_components": 5,
        "missing_strategy": "mean",
        "random_state": 42,
        "outputs": [
            "configuration-specific scores",
            "configuration-specific loadings",
            "configuration-specific explained variance",
            "comparison_summary.csv",
        ],
    }

    (output_dir / "pca_comparison_config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )
    dataset = load_metabolomics_data(
        input_path,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
    )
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

        result.scores.to_csv(output_dir / f"{name}_scores.csv")
        result.loadings.to_csv(output_dir / f"{name}_loadings.csv")
        variance.to_csv(
            output_dir / f"{name}_explained_variance.csv",
            index=False,
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "comparison_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nComparison outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
