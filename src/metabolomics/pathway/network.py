
"""Functional metabolic pathway network analysis utilities.

Source: MetaboAnalyst 6.0 network enrichment results.
Analysis: CRC versus polyp (C vs P).
Database: KEGG.
Organism: Homo sapiens.
Genome reference: GRCh38.

The original network statistics are preserved. No p-values or
adjusted p-values are recalculated.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Pathway": "pathway",
    "Total": "total",
    "Expected": "expected",
    "Hits": "hits",
    "Pval": "raw_p",
    "FDR": "fdr",
}


def load_pathway_network(
    filepath: str | Path,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Load and validate functional pathway network results.

    Parameters
    ----------
    filepath:
        Path to the original network enrichment CSV.
    alpha:
        BH-FDR significance threshold.

    Returns
    -------
    pandas.DataFrame
        Standardized network analysis results.

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If the input data fail validation.
    """

    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Pathway network file not found: {filepath}"
        )

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    try:
        raw = pd.read_csv(filepath)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
        "Pathway network file is empty."
    ) from exc

    if raw.empty:
        raise ValueError("Pathway network file is empty.")

    missing = set(REQUIRED_COLUMNS) - set(raw.columns)

    if missing:
        raise ValueError(
        f"Missing required network columns: {sorted(missing)}"
    )

    results = raw.rename(columns=REQUIRED_COLUMNS).copy()

    results["pathway"] = (
        results["pathway"].astype("string").str.strip()
    )

    if results["pathway"].isna().any():
        raise ValueError("Pathway names contain missing values.")

    if results["pathway"].eq("").any():
        raise ValueError("Pathway names contain empty strings.")

    if results["pathway"].duplicated().any():
        duplicates = results.loc[
            results["pathway"].duplicated(keep=False), "pathway"
        ].tolist()

        raise ValueError(
            f"Duplicate pathway names detected: {duplicates}"
        )

    numeric_columns = [
        "total",
        "expected",
        "hits",
        "raw_p",
        "fdr",
    ]

    for column in numeric_columns:
        results[column] = pd.to_numeric(
            results[column], errors="coerce"
        )

    if results[numeric_columns].isna().any().any():
        bad_columns = results[numeric_columns].columns[
            results[numeric_columns].isna().any()
        ].tolist()

        raise ValueError(
            f"Missing or non-numeric values in: {bad_columns}"
        )

    numeric_values = results[numeric_columns].to_numpy(
        dtype=float
    )

    if not np.isfinite(numeric_values).all():
        raise ValueError("Non-finite numeric values detected.")

    if (results["total"] < 0).any():
        raise ValueError("Pathway total cannot be negative.")

    if (results["expected"] < 0).any():
        raise ValueError("Expected hits cannot be negative.")

    if (results["hits"] < 0).any():
        raise ValueError("Observed hits cannot be negative.")

    if (results["hits"] > results["total"]).any():
        raise ValueError("Observed hits cannot exceed pathway total.")

    for column in ["raw_p", "fdr"]:
        if not results[column].between(0, 1).all():
            raise ValueError(
                f"{column} values must be between 0 and 1."
            )

    if not np.equal(
        results["total"], np.floor(results["total"])
    ).all():
        raise ValueError("Pathway total must contain integer counts.")

    if not np.equal(
        results["hits"], np.floor(results["hits"])
    ).all():
        raise ValueError("Pathway hits must contain integer counts.")

    # Classification uses the source-provided BH-FDR.
    results["significant_fdr"] = results["fdr"] < alpha

    # Record provenance without implying unverified settings.
    results["analysis_type"] = "functional_pathway_network"
    results["comparison"] = "C_vs_P"
    results["database"] = "KEGG"
    results["software"] = "MetaboAnalyst 6.0"
    results["organism"] = "Homo sapiens"
    results["genome_build"] = "GRCh38"
    results["source_file"] = filepath.name
    results["alpha"] = alpha

    return results.reset_index(drop=True)


def summarize_pathway_network(
    results: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize functional pathway network results."""

    required = {
        "pathway",
        "fdr",
        "hits",
        "significant_fdr",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing columns for network summary: {sorted(missing)}"
        )

    significant = results.loc[results["significant_fdr"]]

    top_pathway = None

    if not significant.empty:
        top_pathway = significant.sort_values(
            "fdr", ascending=True
        ).iloc[0]["pathway"]

    return {
        "analysis_type": "functional_pathway_network",
        "comparison": "C_vs_P",
        "total_pathways": int(len(results)),
        "significant_fdr": int(results["significant_fdr"].sum()),
        "non_significant_fdr": int(
            (~results["significant_fdr"]).sum()
        ),
        "alpha": float(results["alpha"].iloc[0])
        if "alpha" in results.columns and len(results)
        else 0.05,
        "top_fdr_pathway": top_pathway,
        "lowest_fdr": float(results["fdr"].min()),
    }
