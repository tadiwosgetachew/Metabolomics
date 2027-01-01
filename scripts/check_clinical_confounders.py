
"""Summarize clinical characteristics and missingness by group."""

import argparse
from pathlib import Path

import pandas as pd

from metabolomics.data import GROUP_COLUMN, load_data

NUMERIC_COLUMNS = [
    "Age at  Consent",
    "BMI [kg/mÂ²]",
]

CATEGORICAL_COLUMNS = [
    "Gender",
    "Smoking condition",
    "Drink   Alcohol?",
]


def main():
    """Generate group-level clinical summaries."""

    parser = argparse.ArgumentParser(
        description="Summarize clinical characteristics by group."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the processed metabolomics dataset.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-column", default=GROUP_COLUMN)

    args = parser.parse_args()
    input_path = args.input

    df = load_data(input_path)

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    groups = df[args.group_column]

    parts = [
        "GROUP SIZES",
        groups.value_counts().to_string(),
        "\nMISSING (%) BY GROUP",
        (
            df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]
            .isna()
            .groupby(groups)
            .mean()
            .T
            .mul(100)
            .round(1)
            .to_string()
        ),
        "\nAGE AND BMI BY GROUP",
        (
            df.groupby(groups)[NUMERIC_COLUMNS]
            .agg(["mean", "std", "median"])
            .round(1)
            .T
            .to_string()
        ),
    ]

    for column in CATEGORICAL_COLUMNS:
        values = (
            df[column]
            .fillna("MISSING")
            .astype(str)
            .str.strip()
        )

        parts.extend([
            f"\n{column} (% within group)",
            (
                pd.crosstab(
                    values,
                    groups,
                    normalize="columns",
                )
                .mul(100)
                .round(1)
                .to_string()
            ),
        ])

    report = "\n".join(parts)
    print(report)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        report,
        encoding="utf-8",
    )

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
