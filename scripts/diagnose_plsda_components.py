
"""Diagnose component-wise response contribution in PLS-DA."""

from pathlib import Path

import numpy as np
import pandas as pd

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory.plsda import run_plsda


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
OUTPUT_PATH = (
    ROOT / "results" / "pairwise_plsda"
    / "plsda_component_diagnostics.csv"
)

COMPARISONS = (
    ("C", "H"),
    ("C", "P"),
    ("H", "P"),
)


def diagnose_model(X, groups, comparison):
    """Calculate component-wise response contribution."""

    result = run_plsda(
        X=X,
        groups=groups,
        n_components=2,
        scaling="standard",
        missing_strategy="mean",
    )

    model = result.model

    T = np.asarray(model.x_scores_, dtype=float)
    Q = np.asarray(model.y_loadings_, dtype=float)

    # Component-wise response contribution.
    t_ss = np.sum(T ** 2, axis=0)
    q_ss = np.sum(Q ** 2, axis=0)

    contribution = t_ss * q_ss
    total = contribution.sum()

    if total > 0:
        contribution_percent = 100 * contribution / total
    else:
        contribution_percent = np.zeros_like(contribution)

    # Rank of centered one-hot response matrix.
    Y = pd.get_dummies(groups).to_numpy(dtype=float)
    response_rank = np.linalg.matrix_rank(Y - Y.mean(axis=0))

    rows = []

    for i in range(len(contribution)):
        rows.append(
            {
                "comparison": comparison,
                "component": f"PLS{i + 1}",
                "response_contribution": contribution[i],
                "response_contribution_percent": contribution_percent[i],
                "score_sum_of_squares": t_ss[i],
                "loading_sum_of_squares": q_ss[i],
                "centered_response_rank": response_rank,
            }
        )

    return rows


def main():
    dataset = load_metabolomics_data(DATA_PATH)

    X = dataset["X"]
    groups = dataset["groups"]

    diagnostics = []

    for group1, group2 in COMPARISONS:
        comparison = f"{group1}_vs_{group2}"

        mask = groups.isin([group1, group2])

        print(f"Diagnosing {comparison}...")

        rows = diagnose_model(
            X.loc[mask],
            groups.loc[mask],
            comparison,
        )

        diagnostics.extend(rows)

    diagnostics = pd.DataFrame(diagnostics)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(OUTPUT_PATH, index=False)

    print("\nCOMPONENT DIAGNOSTICS")
    print(
        diagnostics[
            [
                "comparison",
                "component",
                "response_contribution_percent",
                "centered_response_rank",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
