
"""Compare conventional pathway enrichment and network analysis.

The two analyses share the same C vs P metabolite input but represent
different analytical workflows. Their statistics are never combined.
"""

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "pathway",
    "total",
    "expected",
    "hits",
    "raw_p",
    "fdr",
    "significant_fdr",
}


def compare_pathway_analyses(
    enrichment: pd.DataFrame,
    network: pd.DataFrame,
) -> pd.DataFrame:
    """Compare conventional enrichment and network results.

    Parameters
    ----------
    enrichment:
        Output from load_pathway_enrichment().
    network:
        Output from load_pathway_network().

    Returns
    -------
    pandas.DataFrame
        Outer-joined comparison retaining separate source statistics.
    """

    for name, df in [
        ("enrichment", enrichment),
        ("network", network),
    ]:
        missing = REQUIRED_COLUMNS - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} results missing columns: {sorted(missing)}"
            )

        if df["pathway"].duplicated().any():
            raise ValueError(
                f"{name} results contain duplicate pathway names."
            )

    enrichment_columns = [
        "pathway", "total", "expected", "hits",
        "raw_p", "fdr", "significant_fdr",
    ]

    network_columns = [
        "pathway", "total", "expected", "hits",
        "raw_p", "fdr", "significant_fdr",
    ]

    left = enrichment[enrichment_columns].copy()
    right = network[network_columns].copy()

    comparison = left.merge(
        right,
        on="pathway",
        how="outer",
        suffixes=("_enrichment", "_network"),
        indicator=True,
        validate="one_to_one",
    )

    comparison["in_enrichment"] = (
        comparison["_merge"].isin(["both", "left_only"])
    )
    comparison["in_network"] = (
        comparison["_merge"].isin(["both", "right_only"])
    )

    shared = comparison["_merge"].eq("both")

    # Comparisons are calculated only for pathways present in both sources.
    comparison["hits_match"] = pd.Series(
        pd.NA, index=comparison.index, dtype="boolean"
    )
    comparison["total_match"] = pd.Series(
        pd.NA, index=comparison.index, dtype="boolean"
    )
    comparison["expected_match"] = pd.Series(
        pd.NA, index=comparison.index, dtype="boolean"
    )

    comparison.loc[shared, "hits_match"] = np.isclose(
        comparison.loc[shared, "hits_enrichment"],
        comparison.loc[shared, "hits_network"],
    )

    comparison.loc[shared, "total_match"] = np.isclose(
        comparison.loc[shared, "total_enrichment"],
        comparison.loc[shared, "total_network"],
    )

    comparison.loc[shared, "expected_match"] = np.isclose(
        comparison.loc[shared, "expected_enrichment"],
        comparison.loc[shared, "expected_network"],
    )

    comparison["significance_agreement"] = "not comparable"

    both_significant = (
        shared
        & comparison["significant_fdr_enrichment"].eq(True)
        & comparison["significant_fdr_network"].eq(True)
    )

    neither_significant = (
        shared
        & comparison["significant_fdr_enrichment"].eq(False)
        & comparison["significant_fdr_network"].eq(False)
    )

    enrichment_only = (
        shared
        & comparison["significant_fdr_enrichment"].eq(True)
        & comparison["significant_fdr_network"].eq(False)
    )

    network_only = (
        shared
        & comparison["significant_fdr_enrichment"].eq(False)
        & comparison["significant_fdr_network"].eq(True)
    )

    comparison.loc[
        both_significant, "significance_agreement"
    ] = "Significant in both"

    comparison.loc[
        neither_significant, "significance_agreement"
    ] = "Not significant in either"

    comparison.loc[
        enrichment_only, "significance_agreement"
    ] = "Enrichment only"

    comparison.loc[
        network_only, "significance_agreement"
    ] = "Network only"

    comparison["fdr_difference_network_minus_enrichment"] = (
        comparison["fdr_network"] - comparison["fdr_enrichment"]
    )

    # Keep the original source-specific FDR values.
    comparison["analysis_comparison"] = (
        "Conventional enrichment versus functional network analysis"
    )

    return comparison.drop(columns="_merge").reset_index(drop=True)


def summarize_pathway_comparison(
    comparison: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize agreement between the two pathway analyses."""

    required = {
        "pathway",
        "in_enrichment",
        "in_network",
        "hits_match",
        "total_match",
        "expected_match",
        "significance_agreement",
    }

    missing = required - set(comparison.columns)

    if missing:
        raise ValueError(
            f"Comparison results missing columns: {sorted(missing)}"
        )

    shared = comparison[
        comparison["in_enrichment"] & comparison["in_network"]
    ]

    categories = comparison[
        "significance_agreement"
    ].value_counts()

    both = int(categories.get("Significant in both", 0))
    neither = int(categories.get("Not significant in either", 0))
    enrichment_only = int(categories.get("Enrichment only", 0))
    network_only = int(categories.get("Network only", 0))

    return {
        "total_enrichment_pathways": int(
            comparison["in_enrichment"].sum()
        ),
        "total_network_pathways": int(
            comparison["in_network"].sum()
        ),
        "shared_pathways": int(len(shared)),
        "enrichment_only_pathways": int(
            (~comparison["in_network"]).sum()
        ),
        "network_only_pathways": int(
            (~comparison["in_enrichment"]).sum()
        ),
        "matching_hit_counts": int(shared["hits_match"].sum()),
        "matching_pathway_totals": int(shared["total_match"].sum()),
        "matching_expected_hits": int(
            shared["expected_match"].sum()
        ),
        "significant_in_both": both,
        "not_significant_in_either": neither,
        "significant_in_enrichment_only": enrichment_only,
        "significant_in_network_only": network_only,
        "significance_concordance": (
            (both + neither) / len(shared) if len(shared) else None
        ),
    }
