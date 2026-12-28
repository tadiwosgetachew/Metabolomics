
"""Pairwise PLS-DA and differential analysis integration."""

from dataclasses import dataclass

import pandas as pd

from metabolomics.exploratory.plsda import PLSDAResult, run_plsda
from metabolomics.statistics import run_differential_analysis


@dataclass
class PairwiseAnalysisResult:
    """Results from one pairwise PLS-DA and differential analysis."""

    comparison: str
    group1: str
    group2: str
    plsda: PLSDAResult
    differential: pd.DataFrame
    integrated: pd.DataFrame
    candidates: pd.DataFrame


def _validate_pairwise_inputs(X, groups, comparisons):
    """Validate input data and requested group comparisons."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")

    if X.empty:
        raise ValueError("X cannot be empty.")

    if not X.index.equals(groups.index):
        raise ValueError("X and groups must have identical indices.")

    if not X.index.is_unique:
        raise ValueError("X must have a unique sample index.")

    if groups.isna().any():
        raise ValueError("Group labels cannot contain missing values.")

    if not isinstance(comparisons, (list, tuple)) or not comparisons:
        raise ValueError("comparisons must be a non-empty list or tuple.")

    available_groups = set(groups.unique())

    for pair in comparisons:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(
                "Each comparison must contain exactly two group labels."
            )

        group1, group2 = pair

        if group1 == group2:
            raise ValueError("A comparison must contain two different groups.")

        if group1 not in available_groups or group2 not in available_groups:
            raise ValueError(
                f"Unknown group in comparison {pair}. "
                f"Available groups: {sorted(available_groups, key=str)}"
            )



def _integrate_results(differential, vip_scores, alpha, vip_threshold):
    """Join differential results and VIP scores by metabolite."""

    differential_table = differential.copy()

    # Differential analysis already returns metabolite as a column.
    if "metabolite" not in differential_table.columns:
        raise ValueError(
            "Differential results must contain a 'metabolite' column."
        )

    differential_table["metabolite"] = (
        differential_table["metabolite"].astype(str)
    )

    vip_table = vip_scores.rename("VIP").rename_axis("metabolite").reset_index()
    vip_table["metabolite"] = vip_table["metabolite"].astype(str)

    integrated = differential_table.merge(
        vip_table,
        on="metabolite",
        how="inner",
        validate="one_to_one",
    )

    if len(integrated) != len(differential_table):
        raise ValueError(
            "Not all differential-analysis metabolites matched VIP scores."
        )

    vip_important = integrated["VIP"] > vip_threshold
    differential_significant = integrated["pvalue_adj"] < alpha

    integrated["candidate_class"] = "neither"

    integrated.loc[
        vip_important & differential_significant,
        "candidate_class",
    ] = "high_priority_candidate"

    integrated.loc[
        vip_important & ~differential_significant,
        "candidate_class",
    ] = "plsda_important_only"

    integrated.loc[
        ~vip_important & differential_significant,
        "candidate_class",
    ] = "differential_significant_only"

    return integrated.sort_values(
        ["candidate_class", "VIP", "pvalue_adj"],
        ascending=[True, False, True],
    ).reset_index(drop=True)



def run_pairwise_analysis(
    X,
    groups,
    comparisons=(("C", "H"), ("C", "P"), ("H", "P")),
    alpha=0.05,
    vip_threshold=1.0,
    test="welch",
    pseudocount=None,
):
    """
    Run one-component PLS-DA and differential analysis for each group pair.

    VIP and differential statistics are integrated by metabolite name.
    FDR correction is performed independently within each comparison.

    Returns
    -------
    dict
        PairwiseAnalysisResult objects keyed by comparison name.
    """

    _validate_pairwise_inputs(X, groups, comparisons)

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    if vip_threshold < 0:
        raise ValueError("vip_threshold cannot be negative.")

    results = {}

    for group1, group2 in comparisons:
        comparison = f"{group1}_vs_{group2}"

        mask = groups.isin([group1, group2])

        X_pair = X.loc[mask].copy()
        groups_pair = groups.loc[mask].copy()

        # Exploratory one-component PLS-DA.
        plsda_result = run_plsda(
            X=X_pair,
            groups=groups_pair,
            n_components=1,
            scaling="standard",
            missing_strategy="mean",
        )

        # Independent differential analysis for this pair.
        differential = run_differential_analysis(
            X=X_pair,
            groups=groups_pair,
            group1=group1,
            group2=group2,
            test=test,
            alpha=alpha,
            pseudocount=pseudocount,
        )

        integrated = _integrate_results(
            differential=differential,
            vip_scores=plsda_result.vip_scores,
            alpha=alpha,
            vip_threshold=vip_threshold,
        )

        candidates = integrated.loc[
            integrated["candidate_class"] == "high_priority_candidate"
        ].copy()

        results[comparison] = PairwiseAnalysisResult(
            comparison=comparison,
            group1=group1,
            group2=group2,
            plsda=plsda_result,
            differential=differential,
            integrated=integrated,
            candidates=candidates,
        )

    return results


def summarize_pairwise_candidates(results):
    """Summarize candidate classifications across pairwise comparisons."""

    rows = []

    for comparison, result in results.items():
        counts = result.integrated["candidate_class"].value_counts()

        rows.append({
            "comparison": comparison,
            "group1": result.group1,
            "group2": result.group2,
            "samples": result.plsda.scores.shape[0],
            "metabolites": len(result.integrated),
            "high_priority_candidates": int(
                counts.get("high_priority_candidate", 0)
            ),
            "plsda_important_only": int(
                counts.get("plsda_important_only", 0)
            ),
            "differential_significant_only": int(
                counts.get("differential_significant_only", 0)
            ),
            "neither": int(counts.get("neither", 0)),
        })

    return pd.DataFrame(rows)
