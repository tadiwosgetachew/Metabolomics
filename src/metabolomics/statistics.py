
"""Statistical analysis utilities for metabolomics datasets.

The module provides:
- Welch's independent two-sample t-test
- Mann-Whitney U test
- Benjamini-Hochberg FDR correction
- Fold-change and log2 fold-change calculations
- Differential-metabolite identification

Important:
The initial tests assume independent observations. If multiple samples
belong to the same patient, a patient-aware statistical model may be
needed. Repeated patient IDs are not automatically removed.
"""

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu, ttest_ind


def _validate_inputs(X, groups):
    """Validate metabolite matrix and group labels."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("Metabolite matrix is empty.")

    if not X.columns.is_unique:
        raise ValueError("Metabolite columns must be unique.")

    if not X.index.is_unique:
        raise ValueError(
            "Sample index must be unique to align group labels safely."
        )

    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns):
        raise ValueError("All metabolite columns must be numeric.")

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Infinite metabolite values detected.")

    if isinstance(groups, pd.Series):
        if not groups.index.equals(X.index):
            raise ValueError(
                "Groups index must match X index and order."
            )
        group_values = groups.copy()
    else:
        if len(groups) != len(X):
            raise ValueError(
                "Number of group labels must equal number of samples."
            )
        group_values = pd.Series(groups, index=X.index)

    if group_values.isna().any():
        raise ValueError("Missing group labels detected.")

    if group_values.astype(str).str.strip().eq("").any():
        raise ValueError("Blank group labels detected.")

    return group_values


def adjust_pvalues(pvalues, method="fdr_bh"):
    """Adjust p-values for multiple testing.

    Currently supports Benjamini-Hochberg FDR correction.
    Missing p-values remain missing.
    """
    if method != "fdr_bh":
        raise ValueError("Supported method: 'fdr_bh'.")

    pvalues = pd.Series(pvalues, dtype=float)

    observed = pvalues.dropna()

    if ((observed < 0) | (observed > 1)).any():
        raise ValueError("P-values must be between 0 and 1.")

    adjusted = pd.Series(np.nan, index=pvalues.index, dtype=float)

    if observed.empty:
        return adjusted

    values = observed.to_numpy()
    n_tests = len(values)

    order = np.argsort(values)
    sorted_p = values[order]

    ranks = np.arange(1, n_tests + 1)
    adjusted_sorted = sorted_p * n_tests / ranks

    # Enforce monotonicity from the largest rank backwards.
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    restored = np.empty(n_tests, dtype=float)
    restored[order] = adjusted_sorted

    adjusted.loc[observed.index] = restored

    return adjusted


def compare_groups(
    X,
    groups,
    group1,
    group2,
    test="welch",
):
    """Compare metabolite abundance between two independent groups.

    group1 and group2 define the comparison order.
    """
    groups = _validate_inputs(X, groups)

    if group1 == group2:
        raise ValueError("Choose two different groups.")

    available_groups = set(groups.unique())

    if group1 not in available_groups:
        raise ValueError(f"Group not found: {group1}")

    if group2 not in available_groups:
        raise ValueError(f"Group not found: {group2}")

    if test not in {"welch", "mannwhitney"}:
        raise ValueError(
            "test must be 'welch' or 'mannwhitney'."
        )

    mask1 = groups == group1
    mask2 = groups == group2

    results = []

    for metabolite in X.columns:
        values1 = X.loc[mask1, metabolite].dropna().to_numpy(
            dtype=float
        )
        values2 = X.loc[mask2, metabolite].dropna().to_numpy(
            dtype=float
        )

        mean1 = np.mean(values1) if len(values1) else np.nan
        mean2 = np.mean(values2) if len(values2) else np.nan

        statistic = np.nan
        pvalue = np.nan

        if len(values1) >= 2 and len(values2) >= 2:
            if test == "welch":
                test_result = ttest_ind(
                    values1,
                    values2,
                    equal_var=False,
                    nan_policy="omit",
                )
            else:
                test_result = mannwhitneyu(
                    values1,
                    values2,
                    alternative="two-sided",
                )

            statistic = float(test_result.statistic)
            pvalue = float(test_result.pvalue)

        results.append({
            "metabolite": metabolite,
            "group1": group1,
            "group2": group2,
            "n_group1": len(values1),
            "n_group2": len(values2),
            "mean_group1": mean1,
            "mean_group2": mean2,
            "statistic": statistic,
            "pvalue": pvalue,
        })

    return pd.DataFrame(results)


def calculate_fold_change(
    mean_group1,
    mean_group2,
    pseudocount=None,
):
    """Calculate fold change: mean_group1 / mean_group2.

    By default, both means must be strictly positive.
    A pseudocount is never added implicitly.
    """
    mean_group1 = np.asarray(mean_group1, dtype=float)
    mean_group2 = np.asarray(mean_group2, dtype=float)

    if np.any(~np.isfinite(mean_group1)) or np.any(
        ~np.isfinite(mean_group2)
    ):
        raise ValueError("Means must be finite.")

    if pseudocount is not None:
        if not np.isfinite(pseudocount) or pseudocount <= 0:
            raise ValueError("Pseudocount must be positive and finite.")

        mean_group1 = mean_group1 + pseudocount
        mean_group2 = mean_group2 + pseudocount

    if np.any(mean_group1 <= 0) or np.any(mean_group2 <= 0):
        raise ValueError(
            "Fold change requires positive means. "
            "Specify a justified positive pseudocount if appropriate."
        )

    return mean_group1 / mean_group2


def calculate_log2_fold_change(
    mean_group1,
    mean_group2,
    pseudocount=None,
):
    """Calculate log2 fold change: log2(mean_group1 / mean_group2)."""
    fold_change = calculate_fold_change(
        mean_group1,
        mean_group2,
        pseudocount=pseudocount,
    )

    return np.log2(fold_change)


def identify_significant_metabolites(
    results,
    alpha=0.05,
    pvalue_column="pvalue_adj",
):
    """Return metabolites passing the adjusted p-value threshold."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    if pvalue_column not in results.columns:
        raise ValueError(
            f"Column not found in results: {pvalue_column}"
        )

    return (
        results.loc[results[pvalue_column] < alpha]
        .sort_values(pvalue_column)
        .reset_index(drop=True)
    )


def run_differential_analysis(
    X,
    groups,
    group1,
    group2,
    test="welch",
    alpha=0.05,
    pseudocount=None,
):
    """Run a complete two-group differential analysis.

    Fold change is calculated as group1 / group2.
    Adjusted p-values use Benjamini-Hochberg FDR.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    results = compare_groups(
        X=X,
        groups=groups,
        group1=group1,
        group2=group2,
        test=test,
    )

    results["pvalue_adj"] = adjust_pvalues(results["pvalue"])

    results["fold_change"] = calculate_fold_change(
        results["mean_group1"],
        results["mean_group2"],
        pseudocount=pseudocount,
    )

    results["log2_fold_change"] = calculate_log2_fold_change(
        results["mean_group1"],
        results["mean_group2"],
        pseudocount=pseudocount,
    )

    results["significant"] = results["pvalue_adj"] < alpha

    results["test"] = test
    results["adjustment_method"] = "fdr_bh"
    results["alpha"] = alpha

    return results.sort_values(
        "pvalue_adj",
        na_position="last",
    ).reset_index(drop=True)
