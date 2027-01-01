"""Covariate-adjusted logistic regression, one metabolite at a time.



Outcome: 1 = first group in the comparison label (e.g. C in C_vs_H), 0 = second.
Each metabolite is log-transformed and standardised (OR is per 1 SD of the log
abundance). Values <= 0 cannot be logged and are treated as missing.

Models per comparison
    unadjusted              metabolite only
    adjusted                + age, sex, smoking, alcohol   (primary)
    bmi_subset_without_bmi  adjusted model on patients with BMI recorded
    bmi_subset_with_bmi     same patients, BMI added

Each metabolite gets a status: ok, too_few_samples, constant or fit_failed.
Only ``ok`` rows enter the BH-FDR correction, which is applied separately
within each comparison and each model.
"""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from metabolomics.data import load_data, identify_metabolites, GROUP_COLUMN

DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/association")
COMPARISONS = ("C_vs_H", "C_vs_P")
AGE, BMI = "Age at  Consent", "BMI [kg/mÂ²]"
SEX, SMOKING, ALCOHOL = "Gender", "Smoking condition", "Drink   Alcohol?"
REQUIRED_COLUMNS = [GROUP_COLUMN, AGE, BMI, SEX, SMOKING, ALCOHOL]

# covariate -> (source column, {level: code}); this is the documented encoding
ENCODINGS = {
    "male": (SEX, {"F": 0, "M": 1}),
    "smoker": (SMOKING, {"Non-smoker": 0, "Some days": 1, "Everyday": 1}),
    "daily_drinker": (ALCOHOL, {"No alcohol": 0, "Sometimes": 0,
                                "At least 1 drink/day": 1}),
}
MIN_SAMPLES = 30     # complete cases needed to fit a model
MIN_PER_CLASS = 10   # and in each outcome class
STATUSES = ("ok", "too_few_samples", "constant", "fit_failed")


def validate_inputs(df, comparison):
    """Check columns, metabolites and the comparison label; return its two groups."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")
    parts = comparison.split("_vs_")
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        raise ValueError(f"Comparison must look like 'C_vs_H', got {comparison!r}")
    found = set(df[GROUP_COLUMN].dropna().unique())
    absent = [p for p in parts if p not in found]
    if absent:
        raise ValueError(f"Group label(s) {absent} not in '{GROUP_COLUMN}' "
                         f"(found {sorted(found)})")
    if not identify_metabolites(df):
        raise ValueError("No metabolite columns found")
    return parts


def encode(series, mapping, name):
    """Map levels to codes; unrecognised non-missing values become missing, with a warning."""
    text = series.astype("string").str.strip()
    coded = text.map(mapping)
    unmapped = text[text.notna() & coded.isna()]
    if len(unmapped):
        warnings.warn(f"{name}: {len(unmapped)} value(s) not in the encoding were "
                      f"treated as missing: {sorted(set(unmapped))}")
    return coded


def build_covariates(df):
    out = pd.DataFrame({"age": pd.to_numeric(df[AGE], errors="coerce")}, index=df.index)
    for name, (column, mapping) in ENCODINGS.items():
        out[name] = encode(df[column], mapping, column)
    out["bmi"] = pd.to_numeric(df[BMI], errors="coerce")
    return out.astype(float)


def encoding_table():
    return pd.DataFrame([
        {"covariate": name, "source_column": column, "level": level, "code": code}
        for name, (column, mapping) in ENCODINGS.items() for level, code in mapping.items()
    ])


def fit_one(y, metabolite, covariates):
    """Fit one model. Returns n, status and, if ok, OR per 1 SD with 95% CI and p."""
    values = metabolite.astype(float)
    data = covariates.assign(y=y, m=np.log(values.where(values > 0))).dropna()
    n_crc = int(data["y"].sum())
    result = {"n": len(data), "n_crc": n_crc, "n_other": len(data) - n_crc,
              "n_nonpositive": int((values <= 0).sum())}
    if len(data) < MIN_SAMPLES or min(n_crc, len(data) - n_crc) < MIN_PER_CLASS:
        return {**result, "status": "too_few_samples"}
    spread = data["m"].std()
    if not np.isfinite(spread) or spread <= 1e-8 * max(1.0, abs(data["m"].mean())):
        return {**result, "status": "constant"}
    data["m"] = (data["m"] - data["m"].mean()) / spread
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # non-convergence counts as a failure
            fit = sm.Logit(data["y"], sm.add_constant(data.drop(columns="y"))).fit(disp=0)
        low, high = np.exp(fit.conf_int().loc["m"])
        values_ok = np.isfinite([fit.params["m"], fit.pvalues["m"], low, high]).all()
        if not values_ok:
            raise ValueError("non-finite estimate")
        return {**result, "status": "ok", "beta": fit.params["m"],
                "odds_ratio": np.exp(fit.params["m"]), "ci_low": low, "ci_high": high,
                "p_value": fit.pvalues["m"]}
    except Exception as error:
        return {**result, "status": "fit_failed", "detail": f"{type(error).__name__}: {error}"}


def run_associations(df, comparison):
    positive, negative = validate_inputs(df, comparison)
    sub = df[df[GROUP_COLUMN].isin([positive, negative])]
    y = (sub[GROUP_COLUMN] == positive).astype(int)
    cov = build_covariates(sub)
    main = cov.drop(columns="bmi")
    has_bmi = cov["bmi"].notna()
    models = {
        "unadjusted": main[[]],
        "adjusted": main,
        # same patients with and without BMI, so the two can be compared
        "bmi_subset_without_bmi": main[has_bmi],
        "bmi_subset_with_bmi": cov[has_bmi],
    }
    rows = []
    for name, covariates in models.items():
        for metabolite in identify_metabolites(df):
            index = covariates.index
            rows.append({"comparison": comparison, "model": name, "metabolite": metabolite,
                         **fit_one(y.loc[index], sub.loc[index, metabolite], covariates)})
    table = pd.DataFrame(rows)
    table["fdr"] = np.nan
    for name in models:  # BH within this comparison and model, usable fits only
        ok = (table["model"] == name) & (table["status"] == "ok")
        if ok.any():
            table.loc[ok, "fdr"] = multipletests(table.loc[ok, "p_value"], method="fdr_bh")[1]
    return table


def summarise(table):
    rows = []
    for (comparison, model), group in table.groupby(["comparison", "model"]):
        ok = group[group["status"] == "ok"]
        row = {"comparison": comparison, "model": model, "n_metabolites": len(group)}
        row.update({f"n_{s}": int((group["status"] == s).sum()) for s in STATUSES})
        for label, source in (("samples", "n"), ("crc", "n_crc")):
            row[f"{label}_min"] = int(ok[source].min()) if len(ok) else np.nan
            row[f"{label}_median"] = float(ok[source].median()) if len(ok) else np.nan
            row[f"{label}_max"] = int(ok[source].max()) if len(ok) else np.nan
        row["significant_fdr_05"] = int((ok["fdr"] < 0.05).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    """Run association analyses using configurable input and output paths."""

    parser = argparse.ArgumentParser(
        description="Run covariate-adjusted metabolite association analyses."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_PATH,
        help="Processed input workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for association results.",
    )
    args = parser.parse_args(argv)

    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found: {input_path}"
        )

    df = load_data(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    table = pd.concat(
        [run_associations(df, comparison) for comparison in COMPARISONS],
        ignore_index=True,
    )
    table = table.sort_values(
        ["comparison", "model", "p_value"]
    )
    table.to_csv(
        output_dir / "logistic_associations.csv",
        index=False,
    )

    summary = summarise(table)
    summary.to_csv(
        output_dir / "logistic_summary.csv",
        index=False,
    )
    encoding_table().to_csv(
        output_dir / "covariate_encodings.csv",
        index=False,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
