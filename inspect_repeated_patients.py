
from metabolomics.data import (
    load_data,
    PATIENT_ID_COLUMN,
    GROUP_COLUMN,
    CLINICAL_COLUMNS,
)

filepath = (
    "data/CRC raw data for SUR analysis_ "
    "updated with patient ID.xlsx"
)

df = load_data(filepath)

repeated_ids = (
    df[PATIENT_ID_COLUMN]
    .value_counts()
    .loc[lambda counts: counts > 1]
    .index
)

for patient_id in repeated_ids:
    records = df[df[PATIENT_ID_COLUMN] == patient_id]

    print(f"\nPatient ID: {patient_id}")
    print(f"Number of records: {len(records)}")

    columns = [
        PATIENT_ID_COLUMN,
        GROUP_COLUMN,
        *CLINICAL_COLUMNS,
    ]

    print(records[columns].to_string(index=False))
