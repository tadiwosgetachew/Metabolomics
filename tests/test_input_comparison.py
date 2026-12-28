import numpy as np
import pandas as pd
import pytest

from metabolomics.data import CLINICAL_COLUMNS, PATIENT_ID_COLUMN, load_metabolomics_data
from metabolomics.machine_learning import input_comparison as ic
from metabolomics.machine_learning.datasets import prepare_comparison_from_loaded_data
from metabolomics.machine_learning.pipelines import build_classifier_pipeline
from metabolomics.validation.splitting import permute_labels_by_patient
from sklearn.metrics import roc_auc_score


def make_workbook(path, effect=2.0, n=120, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame(r.lognormal(8, 0.5, (n, 8)), columns=[f"m{i}" for i in range(8)])
    g = np.resize(["C", "H", "P"], n)
    d.loc[g == "C", ["m0", "m1", "m2"]] *= effect
    d["Groups"], d[PATIENT_ID_COLUMN] = g, range(n)
    for c in CLINICAL_COLUMNS:
        d[c] = 1
    d[ic.AGE] = r.integers(30, 80, n)
    d["BMI [kg/mÂ²]"] = r.normal(27, 4, n)
    d[ic.SEX] = r.choice(["M", "F"], n)
    d[ic.SMOKING] = r.choice(["Non-smoker", "Some days", "Everyday"], n)
    d[ic.ALCOHOL] = r.choice(["No alcohol", "Sometimes", "At least 1 drink/day"], n)
    d.loc[d.index[:10], ic.SEX] = np.nan          # missing categorical values must be handled
    d.to_excel(path, index=False, sheet_name="Sheet1")
    return load_metabolomics_data(path)


@pytest.fixture
def data(tmp_path):
    return make_workbook(tmp_path / "d.xlsx")


def test_metabolites_input_matches_existing_all_features_pipeline(data):
    ds = prepare_comparison_from_loaded_data(data, "C_vs_H")
    X = pd.concat([ds.X, ic.clinical_frame(data["metadata"].loc[ds.X.index])], axis=1)
    splits = ic.make_splits(X, ds.y, ds.patient_ids, 1, 42)
    new = ic.fold_scores(lambda: ic.build_pipeline("metabolites", ds.X.columns, 50), X, ds.y, splits)
    old = []
    for train, test in splits:
        model = build_classifier_pipeline(ds.X.shape[1], "all_features", rf_n_estimators=50)
        model.fit(ds.X.iloc[train], ds.y.iloc[train])
        old.append(roc_auc_score(ds.y.iloc[test], model.predict_proba(ds.X.iloc[test])[:, 1]))
    assert np.allclose(new["roc_auc"], old)


def test_inputs_rank_as_expected_and_permutation_detects_signal(data, tmp_path):
    folds, summary = ic.analyse(data, "C_vs_H", ic.INPUTS, 9, 1, 42, 1, tmp_path, n_estimators=40)
    auc = summary.set_index("input")["roc_auc_mean"]
    assert auc["metabolites"] > 0.85 and auc["clinical"] < 0.7
    assert summary.set_index("input").loc["metabolites", "permutation_p"] <= 0.11
    assert (folds.groupby("input").size() == 5).all()


def test_permutation_null_is_centred_on_chance(tmp_path):
    noise = make_workbook(tmp_path / "n.xlsx", effect=1.0, seed=3)
    _, summary = ic.analyse(noise, "C_vs_H", ["metabolites"], 24, 1, 42, 1, tmp_path, n_estimators=40)
    assert abs(summary.loc[0, "null_auc_mean"] - 0.5) < 0.04


def test_permutation_resumes_from_checkpoint(data, tmp_path):
    ic.analyse(data, "C_vs_H", ["metabolites"], 4, 1, 42, 1, tmp_path, n_estimators=30)
    path = next((tmp_path / "permutations").glob("*.csv"))
    first = pd.read_csv(path)
    ic.analyse(data, "C_vs_H", ["metabolites"], 6, 1, 42, 1, tmp_path, n_estimators=30)
    second = pd.read_csv(path)
    assert len(first) == 4 and len(second) == 6
    assert np.allclose(first["score"], second["score"][:4])


def test_unknown_input_is_rejected():
    with pytest.raises(ValueError):
        ic.build_pipeline("bmi", ["m0"])


def test_permute_inputs_limits_which_inputs_are_tested(data, tmp_path):
    _, summary = ic.analyse(data, "C_vs_H", ["clinical", "metabolites"], 3, 1, 42, 1, tmp_path,
                            n_estimators=30, permute_inputs=["metabolites"])
    by_input = summary.set_index("input")
    assert np.isnan(by_input.loc["clinical", "permutation_p"])
    assert not np.isnan(by_input.loc["metabolites", "permutation_p"])


def _three_inputs(data, comparison="C_vs_H", n_estimators=40):
    ds = prepare_comparison_from_loaded_data(data, comparison)
    X = pd.concat([ds.X, ic.clinical_frame(data["metadata"].loc[ds.X.index])], axis=1)
    splits = ic.make_splits(X, ds.y, ds.patient_ids, 2, 42)
    scores = {n: ic.oof_scores(lambda n=n: ic.build_pipeline(n, ds.X.columns, n_estimators), X, ds.y, splits)
              for n in ic.INPUTS}
    return ds, X, scores


def test_bootstrap_interval_excludes_zero_when_metabolites_help(data):
    ds, X, scores = _three_inputs(data)
    boot = ic.bootstrap_contrasts(ds.y, scores, ds.patient_ids, n_boot=200).set_index("contrast")
    assert boot.loc["metabolites - clinical", "ci_low"] > 0
    assert boot.loc["combined - clinical", "ci_low"] > 0


def test_bootstrap_interval_includes_zero_for_equal_inputs():
    r = np.random.default_rng(0)
    y = pd.Series(r.integers(0, 2, 100))
    shared = r.random((2, 100)) + 0.3 * y.to_numpy()
    boot = ic.bootstrap_contrasts(y, {"a": shared, "b": shared.copy()}, pd.Series(range(100)),
                                  contrasts=[("a", "b")], n_boot=100)
    assert boot.loc[0, "difference"] == 0 and boot.loc[0, "ci_low"] == 0 == boot.loc[0, "ci_high"]


def test_block_shuffle_moves_metabolites_but_not_clinical_columns(data):
    ds, X, _ = _three_inputs(data)
    metabolites = list(ds.X.columns)
    shuffled = ic.shuffle_metabolite_block(X, metabolites, seed=1)
    assert shuffled[[ic.AGE, ic.SEX, ic.SMOKING, ic.ALCOHOL]].equals(X[[ic.AGE, ic.SEX, ic.SMOKING, ic.ALCOHOL]])
    assert not shuffled[metabolites].equals(X[metabolites])
    assert np.allclose(np.sort(shuffled["m0"]), np.sort(X["m0"]))
    assert (shuffled[metabolites].round(6).drop_duplicates().shape[0] == X.shape[0])  # whole profiles move


def test_incremental_permutation_detects_added_value_and_is_resumable(data, tmp_path):
    boot, perm = ic.incremental_analysis(data, "C_vs_H", 1, 42, 50, 9, 1, tmp_path, n_estimators=40)
    assert perm["observed_difference"] > 0.2 and perm["p_value"] <= 0.11
    first = pd.read_csv(next((tmp_path / "permutations").glob("*incremental*.csv")))
    ic.incremental_analysis(data, "C_vs_H", 1, 42, 50, 12, 1, tmp_path, n_estimators=40)
    second = pd.read_csv(next((tmp_path / "permutations").glob("*incremental*.csv")))
    assert len(first) == 9 and len(second) == 12 and np.allclose(first["score"], second["score"][:9])


def test_every_input_gets_the_same_shuffles_and_the_same_folds(data, tmp_path):
    ic.analyse(data, "C_vs_H", list(ic.INPUTS), 3, 1, 42, 1, tmp_path, n_estimators=20)
    seeds = [pd.read_csv(f)["seed"] for f in sorted((tmp_path / "permutations").glob("*.csv"))]
    assert len(seeds) == 3 and all(seeds[0].equals(s) for s in seeds)
    ds = prepare_comparison_from_loaded_data(data, "C_vs_H")
    X = pd.concat([ds.X, ic.clinical_frame(data["metadata"].loc[ds.X.index])], axis=1)
    shuffled = permute_labels_by_patient(ds.y, ds.patient_ids, int(seeds[0][0]))
    columns = {"clinical": X[[ic.AGE]], "metabolites": ds.X, "combined": X}
    folds = [ic.make_splits(c, shuffled, ds.patient_ids, 1, 42) for c in columns.values()]
    assert all(np.array_equal(f[0][1], folds[0][0][1]) and np.array_equal(f[3][1], folds[0][3][1]) for f in folds)