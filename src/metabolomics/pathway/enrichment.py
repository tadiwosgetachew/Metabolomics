
"""Conventional pathway enrichment analysis utilities.

Source: MetaboAnalyst 6.0 pathway enrichment results.
Analysis: CRC versus polyp (C vs P).
Database: KEGG.
Organism: Homo sapiens.
Reference: GRCh38, as recorded from the original workflow.

Original statistical results are preserved. No p-values or adjusted
p-values are recalculated by this module.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Pathway Name": "pathway",
    "Total": "total",
    "Expected": "expected",
    "Hits": "hits",
    "Raw p": "raw_p",
    "Holm adjust": "holm_adjust",
    "FDR": "fdr",
}

OPTIONAL_COLUMNS = {
    "log(P)": "log_p",
    "Impact": "impact",
}


def load_pathway_enrichment(
    filepath: str | Path,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Load and validate conventional pathway enrichment results.

    Parameters
    ----------
    filepath:
        Path to the original MetaboAnalyst CSV file.
    alpha:
        Significance threshold used for classification.

    Returns
    -------
    pandas.DataFrame
        Standardized pathway results with original statistics retained.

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
            f"Pathway enrichment file not found: {filepath}"
        )

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    try:
        raw = pd.read_csv(filepath)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
        "Pathway enrichment file is empty."
    ) from exc

    if raw.empty:
        raise ValueError("Pathway enrichment file is empty.")

    missing = set(REQUIRED_COLUMNS) - set(raw.columns)

    if missing:
        raise ValueError(
            f"Missing required pathway columns: {sorted(missing)}"
        )

    rename_map = {
        **REQUIRED_COLUMNS,
        **{
            original: standardized
            for original, standardized in OPTIONAL_COLUMNS.items()
            if original in raw.columns
        },
    }

    results = raw.rename(columns=rename_map).copy()

    results["pathway"] = results["pathway"].astype("string").str.strip()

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
        "holm_adjust",
        "fdr",
    ]

    for column in OPTIONAL_COLUMNS.values():
        if column in results.columns:
            numeric_columns.append(column)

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

    numeric_values = results[numeric_columns].to_numpy(dtype=float)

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

    for column in ["raw_p", "holm_adjust", "fdr"]:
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

    # Retain original statistics; classification is derived separately.
    results["significant_fdr"] = results["fdr"] < alpha
    results["significant_holm"] = results["holm_adjust"] < alpha

    results["analysis_type"] = "conventional_pathway_enrichment"
    results["comparison"] = "C_vs_P"
    results["database"] = "KEGG"
    results["software"] = "MetaboAnalyst 6.0"
    results["organism"] = "Homo sapiens"
    results["genome_build"] = "GRCh38"
    results["source_file"] = filepath.name
    results["alpha"] = alpha

    return results.reset_index(drop=True)


def summarize_pathway_enrichment(
    results: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize conventional pathway enrichment results."""

    required = {
        "pathway",
        "fdr",
        "holm_adjust",
        "hits",
        "significant_fdr",
        "significant_holm",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing columns for pathway summary: {sorted(missing)}"
        )

    significant = results.loc[results["significant_fdr"]]

    top_pathway = None

    if not significant.empty:
        top_pathway = significant.sort_values(
            "fdr", ascending=True
        ).iloc[0]["pathway"]

    return {
        "analysis_type": "conventional_pathway_enrichment",
        "comparison": "C_vs_P",
        "total_pathways": int(len(results)),
        "significant_fdr": int(results["significant_fdr"].sum()),
        "significant_holm": int(results["significant_holm"].sum()),
        "non_significant_fdr": int((~results["significant_fdr"]).sum()),
        "alpha": float(results["alpha"].iloc[0])
        if "alpha" in results.columns and len(results)
        else 0.05,
        "top_fdr_pathway": top_pathway,
        "lowest_fdr": float(results["fdr"].min()),
        "lowest_holm": float(results["holm_adjust"].min()),
    }
