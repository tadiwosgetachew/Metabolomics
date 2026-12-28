
"""Utilities for loading and preparing MetaboAnalyst MSEA-ORA results.

This module processes existing enrichment results. It does not perform ORA
or recalculate the statistical adjustments produced by MetaboAnalyst.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Canonical column names used internally.
COLUMN_ALIASES = {
    "metabolite set": "Metabolite Set",
    "metabolite_set": "Metabolite Set",
    "total": "total",
    "expected": "expected",
    "hits": "hits",
    "raw p": "Raw p",
    "raw_p": "Raw p",
    "holm p": "Holm p",
    "holm adjust": "Holm p",
    "holm_p": "Holm p",
    "fdr": "FDR",
}

REQUIRED_COLUMNS = [
    "Metabolite Set",
    "total",
    "expected",
    "hits",
    "Raw p",
    "Holm p",
    "FDR",
]

NUMERIC_COLUMNS = [
    "total",
    "expected",
    "hits",
    "Raw p",
    "Holm p",
    "FDR",
]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names across MetaboAnalyst MSEA exports."""
    df = df.copy()

    normalized = {}
    for column in df.columns:
        key = str(column).strip().lower()
        normalized[column] = COLUMN_ALIASES.get(key, str(column).strip())

    df = df.rename(columns=normalized)

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"Duplicate columns after normalization: {duplicates}"
        )

    return df


def validate_msea_results(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize a MetaboAnalyst MSEA result DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("MSEA results must be supplied as a pandas DataFrame.")

    if df.empty:
        raise ValueError("MSEA results are empty.")

    df = _normalize_columns(df)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"MSEA results are missing required columns: {missing}"
        )

    df = df.copy()

    # Validate metabolite-set names.
    df["Metabolite Set"] = df["Metabolite Set"].astype("string").str.strip()

    if df["Metabolite Set"].isna().any():
        raise ValueError("Metabolite Set contains missing values.")

    if df["Metabolite Set"].eq("").any():
        raise ValueError("Metabolite Set contains empty names.")

    if df["Metabolite Set"].duplicated().any():
        duplicates = (
            df.loc[
                df["Metabolite Set"].duplicated(keep=False),
                "Metabolite Set",
            ]
            .tolist()
        )
        raise ValueError(f"Duplicate metabolite-set names: {duplicates}")

    # Convert statistical columns to numeric.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[NUMERIC_COLUMNS].isna().any().any():
        bad_columns = df[NUMERIC_COLUMNS].columns[
            df[NUMERIC_COLUMNS].isna().any()
        ].tolist()
        raise ValueError(
            f"Missing or non-numeric values in columns: {bad_columns}"
        )

    if not np.isfinite(df[NUMERIC_COLUMNS].to_numpy()).all():
        raise ValueError("MSEA results contain infinite numeric values.")

    # Counts must be positive/non-negative integers as appropriate.
    for column in ["total", "hits"]:
        values = df[column]

        if (values < 0).any() or not np.equal(
            values, np.floor(values)
        ).all():
            raise ValueError(
                f"Column '{column}' must contain non-negative integers."
            )

    if (df["total"] <= 0).any():
        raise ValueError("'total' must be greater than zero.")

    if (df["hits"] > df["total"]).any():
        raise ValueError("'hits' cannot exceed 'total'.")

    if (df["expected"] <= 0).any():
        raise ValueError("'expected' must be greater than zero.")

    # Probability values must be in (0, 1].
    for column in ["Raw p", "Holm p", "FDR"]:
        if ((df[column] <= 0) | (df[column] > 1)).any():
            raise ValueError(
                f"Column '{column}' must contain values in (0, 1]."
            )

    return df


def prepare_msea_results(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Validate MSEA results and calculate derived enrichment measures.

    The original p-values and adjusted p-values are preserved.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    df = validate_msea_results(df)

    df["Enrichment Ratio"] = df["hits"] / df["expected"]
    df["-log10(p)"] = -np.log10(df["Raw p"])
    df["-log10(FDR)"] = -np.log10(df["FDR"])
    df["Significant_FDR"] = df["FDR"] < alpha
    df["Significant_Holm"] = df["Holm p"] < alpha

    # Retain backward compatibility for existing code
    df["Significant"] = df["Significant_FDR"]

    return df


def load_msea_results(
    filepath: str | Path,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Load, validate, and prepare a MetaboAnalyst MSEA result CSV."""
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"MSEA result file not found: {filepath}"
        )

    if filepath.suffix.lower() != ".csv":
        raise ValueError("MSEA result files must be CSV files.")

    df = pd.read_csv(filepath)

    return prepare_msea_results(df, alpha=alpha)


def compare_msea_results(
    results_ch: pd.DataFrame,
    results_cp: pd.DataFrame,
) -> pd.DataFrame:
    """Compare prepared CRC vs Healthy and CRC vs Polyp MSEA results.

    Returns an outer join so metabolite sets appearing in only one
    comparison are retained.
    """
    ch = prepare_msea_results(results_ch)
    cp = prepare_msea_results(results_cp)

    comparison = ch.merge(
        cp,
        on="Metabolite Set",
        how="outer",
        suffixes=("_C_vs_H", "_C_vs_P"),
        indicator=True,
    )

    return comparison.sort_values(
        by="FDR_C_vs_H",
        na_position="last",
    ).reset_index(drop=True)


def summarize_msea_results(df, alpha=0.05):
    prepared = prepare_msea_results(df, alpha=alpha)

    return {
    "total_metabolite_sets": len(prepared),

    # Primary significance measure
    "significant_sets": int(prepared["Significant_FDR"].sum()),
    "significant_FDR": int(prepared["Significant_FDR"].sum()),

    # Complementary significance measure
    "significant_Holm": int(prepared["Significant_Holm"].sum()),

    "non_significant_sets": int(
        (~prepared["Significant_FDR"]).sum()
    ),

    "alpha": alpha,

    "top_metabolite_set": prepared.loc[
        prepared["FDR"].idxmin(), "Metabolite Set"
    ],

    "lowest_fdr": float(prepared["FDR"].min()),
    "lowest_Holm": float(prepared["Holm p"].min()),
}