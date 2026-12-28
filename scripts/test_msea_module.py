
from pathlib import Path

from metabolomics.pathway.msea import (
    load_msea_results,
    compare_msea_results,
    summarize_msea_results,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Load both original MetaboAnalyst result files.
msea_ch = load_msea_results(
    DATA_DIR / "msea_ora_result_C_vs_H_blood.csv"
)

msea_cp = load_msea_results(
    DATA_DIR / "msea_ora_result_C_vs_P_blood.csv"
)

# Compare the two analyses.
comparison = compare_msea_results(msea_ch, msea_cp)

# Print summaries.
print("\nCRC vs Healthy")
print(summarize_msea_results(msea_ch))

print("\nCRC vs Polyp")
print(summarize_msea_results(msea_cp))

# Verify colorectal cancer signature.
for name, df in [
    ("C vs H", msea_ch),
    ("C vs P", msea_cp),
]:
    crc = df.loc[
        df["Metabolite Set"].str.lower() == "colorectal cancer"
    ]

    print(f"\n{name}: Colorectal cancer signature")
    print(
        crc[
            [
                "Metabolite Set",
                "hits",
                "expected",
                "Enrichment Ratio",
                "Raw p",
                "FDR",
                "Significant",
            ]
        ].to_string(index=False)
    )

print("\nComparison shape:", comparison.shape)
print("\nMSEA module test completed successfully.")
