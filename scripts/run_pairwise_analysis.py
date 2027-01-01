
"""Run pairwise PLS-DA and differential analysis."""

import argparse
from pathlib import Path

import numpy as np

from metabolomics.data import (
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    load_metabolomics_data,
)
from metabolomics.analysis.pairwise import (
    run_pairwise_analysis,
    summarize_pairwise_candidates,
)
from metabolomics.exploratory.plsda import run_plsda


from metabolomics.visualization.plsda import (
    plot_plsda_scores,
    plot_plsda_scores_by_group,
    plot_plsda_vip,
)

# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

ALPHA = 0.05
VIP_THRESHOLD = 1.0
TOP_N_VIP = 20

COMPARISONS = (
    ("C", "H"),
    ("C", "P"),
    ("H", "P"),
)


def calculate_common_axis_range(score_frames, column, padding=0.08):
    """Calculate a common padded axis range across score DataFrames."""

    values = np.concatenate(
        [frame[column].to_numpy(dtype=float) for frame in score_frames]
    )

    minimum = float(values.min())
    maximum = float(values.max())

    span = maximum - minimum

    if span == 0:
        span = max(abs(minimum), 1.0)

    margin = span * padding

    return minimum - margin, maximum + margin


def main():
    """Execute pairwise PLS-DA and differential analysis."""

    parser = argparse.ArgumentParser(
        description="Run pairwise PLS-DA and differential analysis."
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

    print("=" * 65)
    print("PAIRWISE PLS-DA AND DIFFERENTIAL ANALYSIS")
    print("=" * 65)

    dataset = load_metabolomics_data(
        input_path,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
    )

    X = dataset["X"]
    groups = dataset["groups"]

    print(f"\nSamples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")
    print("\nGroup counts:")
    print(groups.value_counts().sort_index())

    # -----------------------------------------------------
    # Primary one-component pairwise analysis.
    # Used for candidate integration.
    # -----------------------------------------------------

    results = run_pairwise_analysis(
        X=X,
        groups=groups,
        comparisons=COMPARISONS,
        alpha=ALPHA,
        vip_threshold=VIP_THRESHOLD,
        test="welch",
    )

    summary = summarize_pairwise_candidates(results)

    summary_path = output_dir / "pairwise_candidate_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\nPAIRWISE CANDIDATE SUMMARY")
    print(summary.to_string(index=False))

    # -----------------------------------------------------
    # Separate two-component exploratory models.
    # These models do not replace the primary models.
    # -----------------------------------------------------

    exploratory_results = {}

    for group1, group2 in COMPARISONS:
        comparison = f"{group1}_vs_{group2}"

        mask = groups.isin([group1, group2])

        X_pair = X.loc[mask]
        groups_pair = groups.loc[mask]

        exploratory_results[comparison] = run_plsda(
            X=X_pair,
            groups=groups_pair,
            n_components=2,
            scaling="standard",
            missing_strategy="mean",
        )

    # Common limits for all pairwise two-component score plots.
    score_frames = [
        result.scores.iloc[:, :2]
        for result in exploratory_results.values()
    ]

    x_range = calculate_common_axis_range(
        score_frames,
        score_frames[0].columns[0],
    )

    y_range = calculate_common_axis_range(
        score_frames,
        score_frames[0].columns[1],
    )

    # -----------------------------------------------------
    # Save outputs for each comparison.
    # -----------------------------------------------------

    for comparison, result in results.items():

        comparison_dir = output_dir / comparison
        comparison_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing {comparison}...")

        # Primary one-component CSV results.
        result.integrated.to_csv(
            comparison_dir / "integrated_results.csv",
            index=False,
        )

        result.candidates.to_csv(
            comparison_dir / "candidate_metabolites.csv",
            index=False,
        )

        result.differential.to_csv(
            comparison_dir / "differential_results.csv",
            index=False,
        )

        # Separate two-component exploratory results.
        exploratory = exploratory_results[comparison]
        exploratory_groups = groups.loc[exploratory.scores.index]

        # PLS1 vs PLS2, using common axis limits.
        exploratory_2d_fig = plot_plsda_scores(
            scores=exploratory.scores,
            groups=exploratory_groups,
            title=f"Two-component PLS-DA: {comparison}",
            x_range=x_range,
            y_range=y_range,
        )

        exploratory_2d_fig.write_html(
            comparison_dir / "plsda_2component_scores_2d.html",
            include_plotlyjs=True,
        )

        # Two-component VIP, kept separate from primary VIP.
        exploratory_vip_fig = plot_plsda_vip(
            vip_scores=exploratory.vip_scores,
            top_n=TOP_N_VIP,
            title=f"Two-component exploratory PLS-DA VIP: {comparison}",
        )

        exploratory_vip_fig.write_html(
            comparison_dir / "plsda_2component_vip.html",
            include_plotlyjs=True,
        )

        # 1D PLS1 scores by group.
        pls1_group_fig = plot_plsda_scores_by_group(
            scores=exploratory.scores,
            groups=exploratory_groups,
            component=exploratory.scores.columns[0],
            title=f"PLS1 Scores by Group: {comparison}",
        )

        pls1_group_fig.write_html(
            comparison_dir / "plsda_1component_scores_by_group.html",
            include_plotlyjs=True,
        )

        print(f"  Samples: {len(result.plsda.scores)}")
        print(f"  Metabolites: {len(result.integrated)}")
        print(f"  High-priority candidates: {len(result.candidates)}")
        print("  Saved two-component score and VIP plots.")
        print(f"  Output: {comparison_dir}")

    print("\n" + "=" * 65)
    print("PAIRWISE ANALYSIS COMPLETED")
    print(f"Results saved under: {output_dir}")
    print("=" * 65)


if __name__ == "__main__":
    main()
