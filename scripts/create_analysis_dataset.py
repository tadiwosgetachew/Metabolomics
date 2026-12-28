
from pathlib import Path


from metabolomics.data import load_data, PATIENT_ID_COLUMN
from metabolomics.sample_structure import (
    deduplicate_by_patient,
    sample_structure_summary,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "CRC raw data for SUR analysis_ updated with patient ID.xlsx"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original workbook.
df = load_data(INPUT_FILE)

print("Original dataset:")
print(sample_structure_summary(df))

# Retain the first record for each patient.
analysis_df, audit_df = deduplicate_by_patient(df, keep="first")

# Validate the result.
assert analysis_df[PATIENT_ID_COLUMN].nunique() == len(analysis_df)
assert analysis_df[PATIENT_ID_COLUMN].notna().all()

if len(analysis_df) != 224:
    raise ValueError(
        f"Expected 224 records, but obtained {len(analysis_df)}. "
        "Check the patient IDs before proceeding."
    )

# Save the analysis dataset and exclusion audit.
analysis_df.to_excel(
    OUTPUT_DIR / "metabolomics_224_samples.xlsx",
    index=False,
)

audit_df.to_csv(
    OUTPUT_DIR / "deduplication_audit.csv",
    index=False,
)

print("\nDeduplicated analysis dataset:")
print(f"Records: {len(analysis_df)}")
print(f"Unique patients: {analysis_df[PATIENT_ID_COLUMN].nunique()}")
print(f"Excluded records: {len(df) - len(analysis_df)}")
print(f"Audit entries: {len(audit_df)}")
print("\nSaved files to:", OUTPUT_DIR)
