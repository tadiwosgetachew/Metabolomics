"""Run from the repo root: python scripts/check_clinical.py  (prints group-level summaries only)"""
from pathlib import Path
import pandas as pd
from metabolomics.data import load_data

df = load_data("data/processed/metabolomics_224_samples.xlsx")
num = ["Age at  Consent", "BMI [kg/mÂ²]"]
cat = ["Gender", "Smoking condition", "Drink   Alcohol?"]
for c in num:
    df[c] = pd.to_numeric(df[c], errors="coerce")

g = df["Groups"]
parts = ["GROUP SIZES", g.value_counts().to_string(),
         "\nMISSING (%) BY GROUP", (df[num + cat].isna().groupby(g).mean().T * 100).round(1).to_string(),
         "\nAGE AND BMI BY GROUP", df.groupby(g)[num].agg(["mean", "std", "median"]).round(1).T.to_string()]
for c in cat:
    values = df[c].fillna("MISSING").astype(str).str.strip()
    parts += [f"\n{c} (% within group)", (pd.crosstab(values, g, normalize="columns") * 100).round(1).to_string()]

report = "\n".join(parts)
print(report)
Path("results").mkdir(exist_ok=True)
Path("results/clinical_check.txt").write_text(report, encoding="utf-8")