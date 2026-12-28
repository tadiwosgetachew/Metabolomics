
"""Training-fold biological signature selection for metabolomics.

A biological signature is selected using two independent criteria:
1. PLS-DA variable importance (VIP) exceeds a specified threshold.
2. Differential abundance is significant after Benjamini-Hochberg FDR correction.

Both analyses are fitted/calculated using only the data supplied to this
module. During cross-validation, callers must pass training-fold data only.
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from metabolomics.exploratory.plsda import PLSDAResult, run_plsda
from metabolomics.statistics import run_differential_analysis


EmptyPolicy = Literal["raise", "allow"]


class EmptyBiologicalSignatureError(ValueError):
    """Raised when no metabolites satisfy the biological signature criteria."""


@dataclass
class BiologicalSignatureResult:
    """Results from training-data-only biological signature selection."""

    plsda_result: PLSDAResult
    differential_results: pd.DataFrame
    combined_results: pd.DataFrame
    signature: pd.DataFrame
    vip_threshold: float
    alpha: float
    comparison: tuple[str, str]

    @property
    def selected_features(self) -> list[str]:
        """Return the selected metabolite names."""
        return self.signature["metabolite"].tolist()

    @property
    def n_selected(self) -> int:
        """Return the number of selected metabolites."""
        return len(self.signature)

    @property
    def is_empty(self) -> bool:
        """Whether no metabolites passed both selection criteria."""
        return self.signature.empty


def select_biological_signature(
    X_train: pd.DataFrame,
    groups_train: pd.Series,
    group1: str,
    group2: str,
    *,
    vip_threshold: float = 1.0,
    alpha: float = 0.05,
    test: Literal["welch", "mannwhitney"] = "welch",
    n_components: int = 1,
    scaling: str = "standard",
    missing_strategy: str = "mean",
    empty_policy: EmptyPolicy = "raise",
) -> BiologicalSignatureResult:
    """Select a biological signature using training samples only.

    The function:
    1. Fits PLS-DA on the supplied training data.
    2. Extracts VIP scores.
    3. Runs differential analysis on the supplied training data.
    4. Applies BH-FDR correction through run_differential_analysis.
    5. Selects metabolites satisfying VIP > vip_threshold and
       adjusted p-value < alpha.

    IMPORTANT:
        In cross-validation, pass only the current training partition.
        Do not pass the complete dataset or an outer test partition.

    Parameters
    ----------
    X_train:
        Training samples by metabolite abundance DataFrame.
    groups_train:
        Training sample group labels, indexed identically to X_train.
    group1, group2:
        The two groups being compared. These must both be present.
    vip_threshold:
        Strict VIP cutoff. Default is 1.0.
    alpha:
        Strict BH-adjusted p-value cutoff. Default is 0.05.
    test:
        Differential test: "welch" or "mannwhitney".
    n_components:
        Number of PLS-DA components. For binary comparisons, one component
        is generally sufficient.
    scaling:
        PLS-DA scaling strategy.
    missing_strategy:
        PLS-DA missing-value strategy.
    empty_policy:
        "raise" raises EmptyBiologicalSignatureError if no metabolites
        pass both criteria. "allow" returns an empty signature so the
        caller can explicitly handle that fold.

    Returns
    -------
    BiologicalSignatureResult
        Contains the fitted PLS-DA result, differential results, combined
        results, and selected biological signature.
    """

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")

    if not isinstance(groups_train, pd.Series):
        raise TypeError("groups_train must be a pandas Series.")

    if not X_train.index.equals(groups_train.index):
        raise ValueError(
            "X_train and groups_train must have identical indexes "
            "in the same order."
        )

    if X_train.empty or X_train.shape[1] == 0:
        raise ValueError("X_train must contain samples and metabolites.")

    if not isinstance(group1, str) or not group1.strip():
        raise ValueError("group1 must be a non-empty string.")

    if not isinstance(group2, str) or not group2.strip():
        raise ValueError("group2 must be a non-empty string.")

    if group1 == group2:
        raise ValueError("group1 and group2 must be different.")

    if not set(groups_train.unique()) == {group1, group2}:
        raise ValueError(
            "groups_train must contain exactly the two requested groups: "
            f"{group1!r} and {group2!r}."
        )

    if vip_threshold < 0:
        raise ValueError("vip_threshold must be non-negative.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")

    if empty_policy not in ("raise", "allow"):
        raise ValueError("empty_policy must be 'raise' or 'allow'.")

    # Fit PLS-DA exclusively on the supplied training samples.
    plsda_result = run_plsda(
        X_train,
        groups_train,
        n_components=n_components,
        scaling=scaling,
        missing_strategy=missing_strategy,
    )

    vip_scores = (
        plsda_result.vip_scores
        .rename_axis("metabolite")
        .rename("vip")
        .reset_index()
    )

    # Calculate differential statistics across all metabolites in the
    # training partition. BH-FDR is therefore applied across this full
    # training-partition feature set, not just the VIP-filtered subset.
    differential_results = run_differential_analysis(
        X_train,
        groups_train,
        group1,
        group2,
        test=test,
        alpha=alpha,
    )

    required_columns = {"metabolite", "pvalue_adj"}

    missing_columns = required_columns.difference(
        differential_results.columns
    )

    if missing_columns:
        raise ValueError(
            "Differential analysis did not return the required columns: "
            f"{sorted(missing_columns)}."
        )

    combined = differential_results.merge(
        vip_scores,
        on="metabolite",
        how="inner",
        validate="one_to_one",
    )

    combined["vip_selected"] = combined["vip"] > vip_threshold
    combined["fdr_selected"] = combined["pvalue_adj"] < alpha

    combined["signature_selected"] = (
        combined["vip_selected"] & combined["fdr_selected"]
    )

    signature = (
        combined.loc[combined["signature_selected"]]
        .sort_values(
            ["pvalue_adj", "vip"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )

    result = BiologicalSignatureResult(
        plsda_result=plsda_result,
        differential_results=differential_results.copy(),
        combined_results=combined.copy(),
        signature=signature,
        vip_threshold=float(vip_threshold),
        alpha=float(alpha),
        comparison=(group1, group2),
    )

    if result.is_empty and empty_policy == "raise":
        raise EmptyBiologicalSignatureError(
            "No metabolites passed both biological signature criteria "
            f"(VIP > {vip_threshold} and BH-adjusted p-value < {alpha}). "
            "Do not silently substitute all metabolites. Consider "
            "recording this fold as having no selected signature."
        )

    return result
