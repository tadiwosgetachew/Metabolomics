
from metabolomics.data import load_data
from metabolomics.quality_control import run_quality_control

filepath = "data/CRC raw data for SUR analysis_ updated with patient ID.xlsx"

df = load_data(filepath)

qc = run_quality_control(df)

print("\nDATASET SUMMARY")
for key, value in qc["summary"].items():
    print(f"{key}: {value}")

print("\nGROUP COUNTS")
print(qc["groups"])

print("\nREPEATED PATIENTS")
print(qc["patients"]["repeated_patients"])

print("\nMETABOLITE QUALITY")
print(qc["metabolites"].to_string(index=False))
