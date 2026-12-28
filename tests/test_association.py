import numpy as np
import pandas as pd
import pytest

from metabolomics import association as a
from metabolomics.data import CLINICAL_COLUMNS, PATIENT_ID_COLUMN


@pytest.fixture
def df():
    r = np.random.default_rng(0)
    n = 150
    d = pd.DataFrame(r.lognormal(8, 0.5, (n, 4)), columns=[f"m{i}" for i in range(4)])
    g = np.resize(["C", "H", "P"], n)
    d.loc[g == "C", "m0"] *= 2
    d["Groups"] = g
    d[PATIENT_ID_COLUMN] = range(n)
    for c in CLINICAL_COLUMNS:
        d[c] = 1
    d[a.AGE] = r.integers(30, 80, n)
    d[a.BMI] = r.normal(27, 4, n)
    d[a.SEX] = r.choice(["M", "F"], n)
    d[a.SMOKING] = r.choice(["Non-smoker", "Some days", "Everyday"], n)
    d[a.ALCOHOL] = r.choice(["No alcohol", "Sometimes", "At least 1 drink/day"], n)
    return d


def row(table, metabolite, model="adjusted"):
    return table[(table.metabolite == metabolite) & (table.model == model)].iloc[0]


def test_real_effect_is_found(df):
    t = a.run_associations(df, "C_vs_H")
    assert row(t, "m0").status == "ok" and row(t, "m0").fdr < 0.05


def test_constant_metabolite_rejected_and_excluded_from_fdr(df):
    df["m1"] = 5.0
    t = a.run_associations(df, "C_vs_H")
    assert row(t, "m1").status == "constant" and np.isnan(row(t, "m1").fdr)


def test_unusable_metabolites_are_flagged(df):
    df["m2"] = -1.0
    df.loc[df.index[:140], "m3"] = np.nan
    t = a.run_associations(df, "C_vs_H")
    assert row(t, "m2").status == "too_few_samples" and row(t, "m2").n == 0
    assert row(t, "m3").status == "too_few_samples" and row(t, "m3").n < a.MIN_SAMPLES


def test_perfect_separation_is_a_fit_failure_not_missing_data(df):
    df["m1"] = np.where(df["Groups"] == "C", 100.0, 1.0) + np.arange(len(df)) * 1e-3
    t = a.run_associations(df, "C_vs_H")
    assert row(t, "m1").status == "fit_failed" and "detail" in t.columns


def test_fdr_ignores_unusable_rows_and_is_per_model(df):
    df["m1"] = 5.0
    t = a.run_associations(df, "C_vs_H")
    ok = t[(t.model == "adjusted") & (t.status == "ok")]
    assert ok.fdr.notna().all() and (ok.fdr >= ok.p_value - 1e-12).all()


def test_input_validation(df):
    with pytest.raises(ValueError, match="Comparison"):
        a.run_associations(df, "CvH")
    with pytest.raises(ValueError, match="Group label"):
        a.run_associations(df, "C_vs_X")
    with pytest.raises(ValueError, match="Missing required"):
        a.run_associations(df.drop(columns=[a.SMOKING]), "C_vs_H")


def test_unmapped_covariate_level_warns(df):
    df.loc[df.index[:3], a.SEX] = "Unknown"
    with pytest.warns(UserWarning, match="not in the encoding"):
        a.run_associations(df, "C_vs_H")


def test_summary_reports_per_model_sample_range(df):
    t = a.run_associations(df, "C_vs_H")
    s = a.summarise(t)
    assert {"samples_min", "samples_max", "n_constant", "n_fit_failed"} <= set(s.columns)
    assert len(s) == 4 and not a.encoding_table().empty