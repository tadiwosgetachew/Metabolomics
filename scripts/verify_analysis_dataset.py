"""Verify the structure and quality of the metabolomics analysis dataset."""
import argparse
import json
from pathlib import Path

from metabolomics.data import (
    load_data,
    identify_metabolites,
    PATIENT_ID_COLUMN,
    GROUP_COLUMN,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "metabolomics_224_samples.xlsx"
)

OUTPUT_FILE = (
    ROOT
    / "results"
    / "qc"
    / "dataset_verification.json"
)


def main():
    """Run dataset quality checks and save a verification report."""

    parser = argparse.ArgumentParser(
        description="Verify the metabolomics analysis dataset."
    )
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--group-column", default=GROUP_COLUMN)
    parser.add_argument(
        "--patient-id-column",
        default=PATIENT_ID_COLUMN,
    )
    parser.add_argument("--expected-samples", type=int, default=224)
    parser.add_argument(
        "--expected-unique-patients",
        type=int,
        default=224,
    )
    parser.add_argument(
        "--expected-metabolite-features",
        type=int,
        default=113,
    )

    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Analysis dataset not found: {args.input}"
        )

    df = load_data(args.input)

    metabolites = identify_metabolites(
        df,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
    )

    missing_metabolites = int(
        df[metabolites].isna().sum().sum()
    )
    unique_patients = int(
        df[args.patient_id_column].nunique()
    )
    missing_patient_ids = int(
        df[args.patient_id_column].isna().sum()
    )
    repeated_patient_ids = int(
        df[args.patient_id_column].duplicated().sum()
    )
    exact_duplicate_rows = int(df.duplicated().sum())

    group_distribution = {
        str(group): int(count)
        for group, count in df[args.group_column].value_counts().items()
    }

    report = {
        "total_records": len(df),
        "unique_patients": unique_patients,
        "metabolite_features": len(metabolites),
        "group_distribution": group_distribution,
        "missing_metabolite_values": missing_metabolites,
        "missing_patient_ids": missing_patient_ids,
        "repeated_patient_ids": repeated_patient_ids,
        "exact_duplicate_rows": exact_duplicate_rows,
        "checks_passed": {
            "expected_samples": len(df) == args.expected_samples,
            "expected_unique_patients": (
                unique_patients == args.expected_unique_patients
            ),
            "no_missing_patient_ids": missing_patient_ids == 0,
            "no_repeated_patient_ids": repeated_patient_ids == 0,
            "expected_metabolite_features": (
                len(metabolites) == args.expected_metabolite_features
            ),
            "no_missing_metabolite_values": missing_metabolites == 0,
        },
    }

    print("\n=== ANALYSIS DATASET VERIFICATION ===")
    print(f"Total records: {len(df)}")
    print(f"Unique patients: {unique_patients}")
    print(f"Metabolite features: {len(metabolites)}")

    print("\nGroup distribution:")
    for group, count in group_distribution.items():
        print(f"{group}: {count}")

    print(f"\nMissing metabolite values: {missing_metabolites}")
    print(f"Missing patient IDs: {missing_patient_ids}")
    print(f"Repeated patient IDs: {repeated_patient_ids}")
    print(f"Exact duplicate rows: {exact_duplicate_rows}")

    failed_checks = [
        name
        for name, passed in report["checks_passed"].items()
        if not passed
    ]

    if failed_checks:
        raise ValueError(
            "Dataset verification failed: "
            + ", ".join(failed_checks)
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nAll verification checks passed.")
    print(f"Verification report saved to: {args.output}")


if __name__ == "__main__":
    main()
