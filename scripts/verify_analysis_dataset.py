
from pathlib import Path

import pandas as pd

from metabolomics.data import (
    load_data,
    identify_metabolites,
    PATIENT_ID_COLUMN,
    GROUP_COLUMN,
)

ROOT = Path(__file__).resolve().parents[1]

filepath = (
    ROOT / "data" / "processed" / "metabolomics_224_samples.xlsx"
)

df = load_data(filepath)
metabolites = identify_metabolites(df)

print("\n=== ANALYSIS DATASET VERIFICATION ===")
print(f"Total records: {len(df)}")
print(f"Unique patients: {df[PATIENT_ID_COLUMN].nunique()}")
print(f"Metabolite features: {len(metabolites)}")

print("\nGroup distribution:")
print(df[GROUP_COLUMN].value_counts())

print("\nMissing metabolite values:")
print(df[metabolites].isna().sum().sum())

print("\nRepeated patient IDs:")
print(df[PATIENT_ID_COLUMN].duplicated().sum())

print("\nExact duplicate rows:")
print(df.duplicated().sum())

assert len(df) == 224
assert df[PATIENT_ID_COLUMN].nunique() == 224
assert df[PATIENT_ID_COLUMN].notna().all()
assert len(metabolites) == 113
assert df[metabolites].isna().sum().sum() == 0

print("\nAll verification checks passed.")
