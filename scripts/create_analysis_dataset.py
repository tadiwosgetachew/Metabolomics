"""Create the patient-deduplicated metabolomics analysis dataset."""
import argparse
from pathlib import Path

from metabolomics.data import load_data, PATIENT_ID_COLUMN
from metabolomics.sample_structure import (
    deduplicate_by_patient,
    sample_structure_summary,
)


def main():
    """Create the analysis dataset and deduplication audit."""

    parser = argparse.ArgumentParser(
        description="Create the patient-deduplicated metabolomics dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the raw dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path for the processed analysis dataset.",
    )
    parser.add_argument(
        "--patient-id-column",
        default=PATIENT_ID_COLUMN,
    )
    parser.add_argument(
        "--expected-samples",
        type=int,
        default=224,
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=None,
        help="Path for the deduplication audit CSV.",
    )

    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {args.input}"
        )

    audit_file = (
        args.audit_output
        if args.audit_output is not None
        else args.output.parent / "deduplication_audit.csv"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit_file.parent.mkdir(parents=True, exist_ok=True)

    df = load_data(args.input)

    print("Original dataset:")
    print(sample_structure_summary(df))

    analysis_df, audit_df = deduplicate_by_patient(
        df,
        keep="first",
    )

    patient_id_column = args.patient_id_column

    if analysis_df[patient_id_column].isna().any():
        raise ValueError("Missing patient IDs remain after deduplication.")

    if analysis_df[patient_id_column].duplicated().any():
        raise ValueError("Repeated patient IDs remain after deduplication.")

    if len(analysis_df) != args.expected_samples:
        raise ValueError(
            f"Expected {args.expected_samples} records, "
            f"but obtained {len(analysis_df)}. "
            "Check the patient IDs before proceeding."
        )

    analysis_df.to_excel(args.output, index=False)
    audit_df.to_csv(audit_file, index=False)

    print(f"Records: {len(analysis_df)}")
    print(f"Unique patients: {analysis_df[patient_id_column].nunique()}")
    print(f"Excluded records: {len(df) - len(analysis_df)}")
    print(f"Audit entries: {len(audit_df)}")
    print("\nSaved files to:", args.output.parent)


if __name__ == "__main__":
    main()
