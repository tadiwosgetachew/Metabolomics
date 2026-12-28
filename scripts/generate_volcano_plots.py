
"""
Generate interactive volcano plots for all pairwise group comparisons.

Working dataset:
    data/processed/metabolomics_224_samples.xlsx

Comparisons:
    C vs H
    C vs P
    P vs H

Outputs:
    results/differential_analysis/
        volcano/
            volcano_C_vs_H.html
            volcano_C_vs_P.html
            volcano_P_vs_H.html
        tables/
            differential_C_vs_H.csv
            differential_C_vs_P.csv
            differential_P_vs_H.csv
"""

from pathlib import Path

import pandas as pd

from metabolomics.data import (
    load_data,
    prepare_dataset,
    GROUP_COLUMN,
)

from metabolomics.statistics import (
    run_differential_analysis,
)

from metabolomics.visualization import plot_volcano


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metabolomics_224_samples.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "differential_analysis"
)

VOLCANO_DIR = OUTPUT_DIR / "volcano"
TABLE_DIR = OUTPUT_DIR / "tables"

COMPARISONS = [
    ("C", "H"),
    ("C", "P"),
    ("P", "H"),
]

ALPHA = 0.05

FOLD_CHANGE_THRESHOLD = 1.0




# ---------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------

def load_analysis_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Analysis dataset not found: {DATA_FILE}"
        )

    df = load_data(DATA_FILE)

    X, metadata = prepare_dataset(df)

    if GROUP_COLUMN not in metadata.columns:
        raise ValueError(
            f"Group column '{GROUP_COLUMN}' "
            "was not found in metadata."
        )

    if len(X) != len(metadata):
        raise ValueError(
            "X and metadata have different numbers of rows."
        )

    # IMPORTANT:
    # The X and metadata indexes may differ even though
    # their rows are in the same original order.
    #
    # Explicitly align the group labels by position.
    groups = pd.Series(
        metadata[GROUP_COLUMN].to_numpy(),
        index=X.index,
        name=GROUP_COLUMN,
    )

    if not X.index.equals(groups.index):
        raise ValueError(
            "Could not align group labels with X."
        )

    if groups.isna().any():
        raise ValueError(
            "Missing group labels detected."
        )

    print("\nAnalysis dataset loaded successfully.")
    print(f"Samples: {len(X)}")
    print(f"Metabolites: {X.shape[1]}")

    print("\nGroup distribution:")
    print(groups.value_counts())

    return X, groups


# ---------------------------------------------------------
# DIFFERENTIAL ANALYSIS
# ---------------------------------------------------------

def run_comparison(X, groups, group1, group2):

    print("\n" + "=" * 60)
    print(f"Running differential analysis: {group1} vs {group2}")
    print("=" * 60)

    results = run_differential_analysis(
        X=X,
        groups=groups,
        group1=group1,
        group2=group2,
        test="welch",
        alpha=ALPHA,
        pseudocount=None,
    )

    if not isinstance(results, pd.DataFrame):
        raise TypeError(
            "run_differential_analysis must return a DataFrame."
        )

    required = {
        "metabolite",
        "pvalue_adj",
        "log2_fold_change",
        "significant",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            "Differential analysis returned unexpected columns. "
            f"Missing: {sorted(missing)}. "
            f"Available: {results.columns.tolist()}"
        )

    results = results.copy()

    # Add comparison labels for provenance.
    results["group1"] = group1
    results["group2"] = group2

    return results


# ---------------------------------------------------------
# PLOT GENERATION
# ---------------------------------------------------------

def generate_volcano(results, group1, group2):

    filename = f"volcano_{group1}_vs_{group2}.html"

    output_path = VOLCANO_DIR / filename

    title = (
        f"Metabolomics Volcano Plot: "
        f"{group1} vs {group2}"
    )

    fig = plot_volcano(
        results=results,
        output_path=output_path,
        alpha=ALPHA,
        fold_change_threshold=FOLD_CHANGE_THRESHOLD,
        title=title,
        show=False,
    )

    return fig


# ---------------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------------

def main():

    VOLCANO_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, groups = load_analysis_data()

    all_results = {}

    for group1, group2 in COMPARISONS:

        results = run_comparison(
            X=X,
            groups=groups,
            group1=group1,
            group2=group2,
        )

        # Save differential analysis table.
        csv_path = (
            TABLE_DIR
            / f"differential_{group1}_vs_{group2}.csv"
        )

        results.to_csv(
            csv_path,
            index=False,
        )

        print(f"\nResults table saved: {csv_path}")

        # Generate interactive volcano plot.
        generate_volcano(
            results=results,
            group1=group1,
            group2=group2,
        )

        all_results[f"{group1}_vs_{group2}"] = results

        # Report results.
        significant_count = int(
            results["significant"].sum()
        )

        print("\nComparison summary:")
        print(f"Comparison: {group1} vs {group2}")
        print(f"Metabolites tested: {len(results)}")
        print(
            "FDR-significant metabolites: "
            f"{significant_count}"
        )

        upregulated_count = int(
    (
        (results["pvalue_adj"] < ALPHA)
        & (results["log2_fold_change"] >= FOLD_CHANGE_THRESHOLD)
    ).sum()
)

        downregulated_count = int(
            (
                (results["pvalue_adj"] < ALPHA)
                & (results["log2_fold_change"] <= -FOLD_CHANGE_THRESHOLD)
            ).sum()
        )

        print(f"Upregulated (by volcano thresholds): {upregulated_count}")
        print(f"Downregulated (by volcano thresholds): {downregulated_count}")

    print("\n" + "=" * 60)
    print("ALL VOLCANO PLOTS GENERATED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated interactive plots:")

    for group1, group2 in COMPARISONS:
        print(
            VOLCANO_DIR
            / f"volcano_{group1}_vs_{group2}.html"
        )


if __name__ == "__main__":
    main()

"""
Generate interactive volcano plots for all pairwise group comparisons.

Working dataset:
    data/processed/metabolomics_224_samples.xlsx

Comparisons:
    C vs H
    C vs P
    P vs H

Outputs:
    results/differential_analysis/
        volcano/
            volcano_C_vs_H.html
            volcano_C_vs_P.html
            volcano_P_vs_H.html
        tables/
            differential_C_vs_H.csv
            differential_C_vs_P.csv
            differential_P_vs_H.csv
"""

from pathlib import Path

import pandas as pd

from metabolomics.data import (
    load_data,
    prepare_dataset,
    GROUP_COLUMN,
)

from metabolomics.statistics import (
    run_differential_analysis,
)

from metabolomics.visualization import plot_volcano


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "metabolomics_224_samples.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "differential_analysis"
)

VOLCANO_DIR = OUTPUT_DIR / "volcano"
TABLE_DIR = OUTPUT_DIR / "tables"

COMPARISONS = [
    ("C", "H"),
    ("C", "P"),
    ("P", "H"),
]

ALPHA = 0.05

FOLD_CHANGE_THRESHOLD = 1.0




# ---------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------

def load_analysis_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Analysis dataset not found: {DATA_FILE}"
        )

    df = load_data(DATA_FILE)

    X, metadata = prepare_dataset(df)

    if GROUP_COLUMN not in metadata.columns:
        raise ValueError(
            f"Group column '{GROUP_COLUMN}' "
            "was not found in metadata."
        )

    if len(X) != len(metadata):
        raise ValueError(
            "X and metadata have different numbers of rows."
        )

    # IMPORTANT:
    # The X and metadata indexes may differ even though
    # their rows are in the same original order.
    #
    # Explicitly align the group labels by position.
    groups = pd.Series(
        metadata[GROUP_COLUMN].to_numpy(),
        index=X.index,
        name=GROUP_COLUMN,
    )

    if not X.index.equals(groups.index):
        raise ValueError(
            "Could not align group labels with X."
        )

    if groups.isna().any():
        raise ValueError(
            "Missing group labels detected."
        )

    print("\nAnalysis dataset loaded successfully.")
    print(f"Samples: {len(X)}")
    print(f"Metabolites: {X.shape[1]}")

    print("\nGroup distribution:")
    print(groups.value_counts())

    return X, groups


# ---------------------------------------------------------
# DIFFERENTIAL ANALYSIS
# ---------------------------------------------------------

def run_comparison(X, groups, group1, group2):

    print("\n" + "=" * 60)
    print(f"Running differential analysis: {group1} vs {group2}")
    print("=" * 60)

    results = run_differential_analysis(
        X=X,
        groups=groups,
        group1=group1,
        group2=group2,
        test="welch",
        alpha=ALPHA,
        pseudocount=None,
    )

    if not isinstance(results, pd.DataFrame):
        raise TypeError(
            "run_differential_analysis must return a DataFrame."
        )

    required = {
        "metabolite",
        "pvalue_adj",
        "log2_fold_change",
        "significant",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            "Differential analysis returned unexpected columns. "
            f"Missing: {sorted(missing)}. "
            f"Available: {results.columns.tolist()}"
        )

    results = results.copy()

    # Add comparison labels for provenance.
    results["group1"] = group1
    results["group2"] = group2

    return results


# ---------------------------------------------------------
# PLOT GENERATION
# ---------------------------------------------------------

def generate_volcano(results, group1, group2):

    filename = f"volcano_{group1}_vs_{group2}.html"

    output_path = VOLCANO_DIR / filename

    title = (
        f"Metabolomics Volcano Plot: "
        f"{group1} vs {group2}"
    )

    fig = plot_volcano(
        results=results,
        output_path=output_path,
        alpha=ALPHA,
        fold_change_threshold=FOLD_CHANGE_THRESHOLD,
        title=title,
        show=False,
    )

    return fig


# ---------------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------------

def main():

    VOLCANO_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, groups = load_analysis_data()

    all_results = {}

    for group1, group2 in COMPARISONS:

        results = run_comparison(
            X=X,
            groups=groups,
            group1=group1,
            group2=group2,
        )

        # Save differential analysis table.
        csv_path = (
            TABLE_DIR
            / f"differential_{group1}_vs_{group2}.csv"
        )

        results.to_csv(
            csv_path,
            index=False,
        )

        print(f"\nResults table saved: {csv_path}")

        # Generate interactive volcano plot.
        generate_volcano(
            results=results,
            group1=group1,
            group2=group2,
        )

        all_results[f"{group1}_vs_{group2}"] = results

        # Report results.
        significant_count = int(
            results["significant"].sum()
        )

        print("\nComparison summary:")
        print(f"Comparison: {group1} vs {group2}")
        print(f"Metabolites tested: {len(results)}")
        print(
            "FDR-significant metabolites: "
            f"{significant_count}"
        )

        upregulated_count = int(
            (
                (results["pvalue_adj"] < ALPHA)
                & (
                    results["log2_fold_change"]
                    >= FOLD_CHANGE_THRESHOLD
                )
            ).sum()
        )

        downregulated_count = int(
            (
                (results["pvalue_adj"] < ALPHA)
                & (
                    results["log2_fold_change"]
                    <= -FOLD_CHANGE_THRESHOLD
                )
            ).sum()
        )

        print(
            f"Upregulated (by volcano thresholds): {upregulated_count}"
        )

        print(
            f"Downregulated (by volcano thresholds): {downregulated_count}"
        )

    print("\n" + "=" * 60)
    print("ALL VOLCANO PLOTS GENERATED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated interactive plots:")

    for group1, group2 in COMPARISONS:
        print(
            VOLCANO_DIR
            / f"volcano_{group1}_vs_{group2}.html"
        )


if __name__ == "__main__":
    main()
