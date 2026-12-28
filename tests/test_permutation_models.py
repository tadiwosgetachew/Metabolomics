import json

import numpy as np
import pandas as pd
import pytest

from metabolomics.machine_learning import permutation_models as pm
from test_input_comparison import make_workbook


@pytest.fixture
def data(tmp_path):
    return make_workbook(tmp_path / "d.xlsx")


def test_nested_job_finds_signal_and_records_a_valid_k_each_fold(data, tmp_path):
    row = pm.run_job(data, "C_vs_H", "elastic_net", 4, 1, 42, 1, output_dir=tmp_path, rf_trees=30)
    assert row["observed_auc"] > 0.85 and row["n_folds"] == 5 and row["p_value"] <= 0.21
    assert set(json.loads(row["selected_k_distribution"])) <= {str(k) for k in (5, 8)}   # grid, clipped to 8 features
    assert abs(row["null_mean"] - 0.5) < 0.15


def test_settings_file_describes_the_nested_design(data, tmp_path):
    pm.run_job(data, "C_vs_H", "svm", 2, 1, 42, 1, output_dir=tmp_path)
    record = json.loads((tmp_path / "pipeline_settings.json").read_text())["C_vs_H_svm"]
    assert record["k_candidates"] == list(pm.K_CANDIDATES) and record["inner_splits"] == pm.INNER_SPLITS
    assert record["tie_break"] == "smaller k" and record["classifier"] == "SVC"
    assert "outer training fold only" in record["selection"]


def test_observed_and_every_permutation_use_the_same_nested_procedure(data, tmp_path, monkeypatch):
    seen, real = [], pm._nested_cv_scores

    def spy(**kwargs):
        seen.append((kwargs["model"], kwargs["repeats"], kwargs["random_state"], kwargs["rf_trees"]))
        return real(**kwargs)

    monkeypatch.setattr(pm, "_nested_cv_scores", spy)
    pm.run_job(data, "C_vs_H", "elastic_net", 3, 1, 42, 1, output_dir=tmp_path)
    assert len(seen) == 1 + 3 and len(set(seen)) == 1


def test_rerun_reuses_saved_permutations_and_extends(data, tmp_path):
    first = pm.run_job(data, "C_vs_H", "elastic_net", 3, 1, 42, 1, output_dir=tmp_path)
    path = next((tmp_path / "checkpoints").glob("*.csv"))
    before = pd.read_csv(path)
    again = pm.run_job(data, "C_vs_H", "elastic_net", 3, 1, 42, 1, output_dir=tmp_path)
    extended = pm.run_job(data, "C_vs_H", "elastic_net", 5, 1, 42, 1, output_dir=tmp_path)
    after = pd.read_csv(path)
    assert again["p_value"] == first["p_value"] and again["observed_auc"] == first["observed_auc"]
    assert len(before) == 3 and len(after) == 5 and extended["n_permutations"] == 5
    assert np.allclose(before["score"], after["score"][:3])


def test_holm_adjustment_matches_hand_calculation():
    assert np.allclose(pm.holm_adjust([0.001, 0.02, 0.04], family_size=6), [0.006, 0.1, 0.16])
    assert np.allclose(pm.holm_adjust([1 / 201] * 6), 6 / 201)


def test_summary_upserts_and_flags_incomplete_family(tmp_path):
    for comparison in ("C_vs_H", "C_vs_P"):
        pm.save_row({"comparison": comparison, "model": "svm", "p_value": 0.005}, tmp_path / "s.csv")
    pm.save_row({"comparison": "C_vs_H", "model": "svm", "p_value": 0.01}, tmp_path / "s.csv")
    table = pd.read_csv(tmp_path / "s.csv")
    assert len(table) == 2 and not table["holm_family_complete"].any()