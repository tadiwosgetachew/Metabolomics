
"""Generate interactive PCA figures from saved PCA results."""

from pathlib import Path

import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.visualization.pca import save_pca_figures


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
PCA_DIR = PROJECT_ROOT / "results" / "pca"
COMPARISON_DIR = PCA_DIR / "comparison"
OUTPUT_DIR = PCA_DIR / "visualizations"

CONFIGURATIONS = {
    "raw_standard": (PCA_DIR, None),
    "log2_standard": (COMPARISON_DIR, "log2_standard"),
    "raw_pareto": (COMPARISON_DIR, "raw_pareto"),
    "log2_pareto": (COMPARISON_DIR, "log2_pareto"),
}


def load_pca_results(directory, prefix=None, reference_groups=None):
    """Load PCA results and restore group labels when necessary."""

    if prefix is None:
        filenames = {
            "scores": "pca_scores.csv",
            "loadings": "pca_loadings.csv",
            "variance": "pca_explained_variance.csv",
        }
    else:
        filenames = {
            "scores": f"{prefix}_scores.csv",
            "loadings": f"{prefix}_loadings.csv",
            "variance": f"{prefix}_explained_variance.csv",
        }

    paths = {
        name: directory / filename
        for name, filename in filenames.items()
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} result: {path}"
            )

    scores_table = pd.read_csv(
        paths["scores"], index_col=0
    )
    loadings = pd.read_csv(
        paths["loadings"], index_col=0
    )
    variance = pd.read_csv(paths["variance"])

    if "Groups" in scores_table.columns:
        groups = scores_table.pop("Groups")
    else:
        if reference_groups is None:
            raise ValueError(
                f"Groups missing from {paths['scores']} "
                "and no reference groups were provided."
            )

        groups = reference_groups.reindex(scores_table.index)

    scores = scores_table

    if not {"PC1", "PC2"}.issubset(scores.columns):
        raise ValueError(
            f"PC1 and PC2 missing from {paths['scores']}"
        )

    if groups.isna().any():
        missing = groups[groups.isna()].index.tolist()[:5]
        raise ValueError(
            f"Missing group labels for samples: {missing}"
        )

    if not scores.index.equals(groups.index):
        raise ValueError(
            f"Sample index mismatch in {paths['scores']}"
        )

    if not scores.index.is_unique:
        raise ValueError(
            f"Duplicate sample IDs in {paths['scores']}"
        )

    return scores, loadings, variance, groups


def main():
    print("Loading reference sample groups...")

    dataset = load_metabolomics_data(DATA_PATH)
    reference_groups = dataset["groups"]

    print("Reference group counts:")
    print(reference_groups.value_counts().sort_index())

    print("\nGenerating PCA visualizations from saved results")
    print("=" * 55)

    for configuration, (directory, prefix) in CONFIGURATIONS.items():
        print(f"\nConfiguration: {configuration}")

        scores, loadings, variance, groups = load_pca_results(
            directory=directory,
            prefix=prefix,
            reference_groups=reference_groups,
        )

        output = OUTPUT_DIR / configuration

        saved_files = save_pca_figures(
            scores=scores,
            loadings=loadings,
            explained_variance=variance,
            groups=groups,
            output_dir=output,
            prefix=configuration,
            export_png=False,
        )

        print(f"Samples: {len(scores)}")
        print(f"Metabolites: {len(loadings)}")
        print(f"Group counts:\n{groups.value_counts().sort_index()}")
        print(f"Figures generated: {len(saved_files)}")

        for path in saved_files:
            print(f"  {path.relative_to(PROJECT_ROOT)}")

    print("\n" + "=" * 55)
    print("PCA visualization generation completed.")
    print(f"Output directory: {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
