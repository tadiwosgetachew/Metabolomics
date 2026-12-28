
import pandas as pd
import pytest

from metabolomics.quality_control import (
    dataset_overview,
    missingness_report,
    duplicate_sample_report,
    repeated_patient_report,
    group_sample_counts,
    run_quality_control,
)


def make_test_dataset():
    return pd.DataFrame({
        "Groups": ["H", "C", "H", "C"],
        "Patient   ID": [101, 102, 101, 104],
        "Age at  Consent": [30, 45, 30, 50],
        "Gender": ["F", "M", "F", "M"],
        "Smoking condition": ["No", "Yes", "No", "No"],
        "Drink   Alcohol?": ["No", "Yes", "No", "No"],
        "Diagnosis": ["Healthy", "CRC", "Healthy", "CRC"],
        "Stage": [None, "II", None, "III"],
        "Height [cm]": [160, 170, 160, 175],
        "Weight [kg]": [55, 70, 55, 80],
        "BMI [kg/mÂ²]": [21.5, 24.2, 21.5, 26.1],
        "Metabolite_A": [10.0, 20.0, 11.0, 30.0],
        "Metabolite_B": [5.0, 8.0, 5.5, 12.0],
    })


def test_dataset_overview():
    df = make_test_dataset()
    result = dataset_overview(df)

    assert result.loc[0, "value"] == 4
    assert result.loc[1, "value"] == 13


def test_missingness_report():
    df = make_test_dataset()
    result = missingness_report(df)

    stage = result.loc[result["column"] == "Stage"]

    assert stage["missing_count"].iloc[0] == 2


def test_duplicate_sample_report():
    df = make_test_dataset()
    result = duplicate_sample_report(df)

    assert result["duplicate_row_count"] == 0


def test_repeated_patient_report():
    df = make_test_dataset()
    result = repeated_patient_report(df)

    assert result["repeated_patient_count"] == 1
    assert result["repeated_patients"].iloc[0]["patient_id"] == 101


def test_group_sample_counts():
    df = make_test_dataset()
    result = group_sample_counts(df)

    counts = dict(zip(result["group"], result["sample_count"]))

    assert counts["H"] == 2
    assert counts["C"] == 2


def test_quality_control_returns_all_reports():
    df = make_test_dataset()
    result = run_quality_control(df)

    expected = {
        "summary",
        "overview",
        "missingness",
        "duplicates",
        "patients",
        "groups",
        "metabolites",
    }

    assert set(result.keys()) == expected
    assert result["summary"]["sample_count"] == 4
    assert result["summary"]["metabolite_count"] == 2


def test_quality_control_does_not_modify_input():
    df = make_test_dataset()
    original = df.copy(deep=True)

    run_quality_control(df)

    pd.testing.assert_frame_equal(df, original)


def test_quality_control_rejects_non_dataframe():
    with pytest.raises(TypeError):
        run_quality_control([1, 2, 3])
