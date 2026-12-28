"""Clinical-only vs metabolites-only vs combined random forest, with permutation tests.

All three inputs use the same fixed random forest and the same patient-grouped,
repeated 5-fold outer splits, so their scores are directly comparable. There is
no tuning, so no inner loop is needed. Imputation and encoding are fitted inside
each training fold. The metabolites-only input is the existing ``all_features``
pipeline. Clinical inputs are age, sex, smoking and alcohol; BMI is left out
because it is missing far more often in CRC and polyp patients.

The permutation test shuffles one outcome label per patient, reruns the whole
cross-validation, and uses p = (1 + #null >= observed) / (1 + #permutations).
Each (comparison, input) run is checkpointed, so an interrupted run resumes.

Incremental value (does adding metabolites help beyond the clinical variables?)
    * Paired patient-level bootstrap: out-of-fold predictions from all three inputs share the
      same folds; patients are resampled and the AUC differences recomputed (95% interval).
    * Optional metabolite-block permutation (--incremental-permutations): metabolite profiles
      are shuffled across patients while each patient's clinical variables and outcome stay
      fixed, and combined-minus-clinical AUC is compared with that null. Needs one row per
      patient (the curated file).
Shuffles use the same seed sequence for every input, so permutation n is the same shuffle
for all of them.
"""
import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from metabolomics.association import AGE, SEX, SMOKING, ALCOHOL
from metabolomics.data import load_metabolomics_data
from metabolomics.machine_learning.datasets import prepare_comparison_from_loaded_data
from metabolomics.validation.splitting import make_repeated_splits, permute_labels_by_patient

DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/input_comparison")
COMPARISONS = ("C_vs_H", "C_vs_P")
INPUTS = ("clinical", "metabolites", "combined")
NUMERIC, CATEGORY = [AGE], [SEX, SMOKING, ALCOHOL]
N_SPLITS = 5


def clinical_frame(metadata):
    """Age as a number; categories as stripped strings with NaN for missing."""
    out = pd.DataFrame({AGE: pd.to_numeric(metadata[AGE], errors="coerce")}, index=metadata.index)
    for column in CATEGORY:
        text = metadata[column].astype("string").str.strip()
        out[column] = text.astype(object).where(text.notna(), np.nan)
    return out


def build_pipeline(input_name, metabolite_columns, n_estimators=300, random_state=42):
    if input_name not in INPUTS:
        raise ValueError(f"input must be one of {INPUTS}")
    parts = []
    if input_name in ("metabolites", "combined"):
        parts.append(("metabolites", SimpleImputer(strategy="median"), list(metabolite_columns)))
    if input_name in ("clinical", "combined"):
        parts.append(("age", SimpleImputer(strategy="median"), NUMERIC))
        parts.append(("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")), CATEGORY))
    forest = RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                    random_state=random_state, n_jobs=1)
    return Pipeline([("prepare", ColumnTransformer(parts)), ("classifier", forest)])


def make_splits(X, y, patient_ids, repeats, random_state):
    return make_repeated_splits(X, y, n_splits=N_SPLITS, n_repeats=repeats,
                                random_state=random_state, patient_ids=patient_ids)


def fold_scores(pipeline_factory, X, y, splits):
    """AUC and balanced accuracy per outer fold; works for models with or without predict_proba."""
    rows = []
    for number, (train, test) in enumerate(splits):
        model = pipeline_factory().fit(X.iloc[train], y.iloc[train])
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X.iloc[test])[:, 1]
        else:  # e.g. SVC without probability estimates
            score = model.decision_function(X.iloc[test])
        rows.append({"repeat": number // N_SPLITS + 1, "fold": number % N_SPLITS + 1,
                     "roc_auc": roc_auc_score(y.iloc[test], score),
                     "balanced_accuracy": balanced_accuracy_score(
                         y.iloc[test], model.predict(X.iloc[test]))})
    return pd.DataFrame(rows)


def _null_score(pipeline_factory, X, y, patient_ids, seed, repeats, random_state):
    shuffled = permute_labels_by_patient(y, patient_ids, seed)
    splits = make_splits(X, shuffled, patient_ids, repeats, random_state)
    return fold_scores(pipeline_factory, X, shuffled, splits)["roc_auc"].mean()


def _fingerprint(X, y, patient_ids):
    digest = hashlib.sha256()
    for obj in (X, y, patient_ids):
        digest.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
    return digest.hexdigest()[:10]


def permutation_test(pipeline_factory, X, y, patient_ids, observed, n_permutations,
                     repeats, random_state, n_jobs, checkpoint, null_score=None):
    """Resumable permutation test; ``null_score`` defaults to patient-level label shuffling."""
    null_score = null_score or _null_score
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame(
        columns=["permutation", "seed", "score"])
    seeds = np.random.SeedSequence(random_state).spawn(max(n_permutations, 1))
    pending = [n for n in range(1, n_permutations + 1) if n not in set(done["permutation"])]
    size = max(n_jobs, 1)   # one permutation per worker, saved as soon as the batch ends
    for start in range(0, len(pending), size):
        batch = pending[start:start + size]
        batch_seeds = [int(seeds[n - 1].generate_state(1)[0]) for n in batch]
        scores = Parallel(n_jobs=n_jobs)(
            delayed(null_score)(pipeline_factory, X, y, patient_ids, s, repeats, random_state)
            for s in batch_seeds)
        new = pd.DataFrame({"permutation": batch, "seed": batch_seeds, "score": scores})
        new.to_csv(checkpoint, mode="a", index=False, header=not checkpoint.exists())
        if done.empty:
            done = new.copy()
        elif not new.empty:
            done = pd.concat([done, new], ignore_index=True)
    null = pd.read_csv(checkpoint)
    null = null[null["permutation"] <= n_permutations]["score"].to_numpy(dtype=float)
    return (1 + np.sum(null >= observed)) / (len(null) + 1), null


def analyse(data, comparison, inputs, n_permutations, repeats, random_state, n_jobs,
            output_dir, n_estimators=300, permute_inputs=None):
    ds = prepare_comparison_from_loaded_data(data, comparison)
    clinical = clinical_frame(data["metadata"].loc[ds.X.index])
    X = pd.concat([ds.X, clinical], axis=1)
    y, patients, metabolites = ds.y, ds.patient_ids, list(ds.X.columns)
    splits = make_splits(X, y, patients, repeats, random_state)   # shared by every input
    fingerprint = _fingerprint(X, y, patients)
    folds, summary = [], []
    for name in inputs:
        factory = lambda name=name: build_pipeline(name, metabolites, n_estimators, random_state)
        scores = fold_scores(factory, X, y, splits).assign(comparison=comparison, input=name)
        folds.append(scores)
        row = {"comparison": comparison, "input": name, "n_samples": len(y),
               "n_features": (len(metabolites) if name != "clinical" else 0)
                             + (len(CATEGORY) + len(NUMERIC) if name != "metabolites" else 0),
               "roc_auc_mean": scores["roc_auc"].mean(), "roc_auc_sd": scores["roc_auc"].std(),
               "balanced_accuracy_mean": scores["balanced_accuracy"].mean(),
               "n_folds": len(scores)}
        if n_permutations > 0 and (permute_inputs is None or name in permute_inputs):
            checkpoint = (Path(output_dir) / "permutations"
                          / f"{comparison}_{name}_r{repeats}_s{random_state}_t{n_estimators}_{fingerprint}.csv")
            p, null = permutation_test(factory, X, y, patients, row["roc_auc_mean"],
                                       n_permutations, repeats, random_state, n_jobs, checkpoint)
            row.update(n_permutations=len(null), permutation_p=p,
                       null_auc_mean=null.mean(), null_auc_95th=np.percentile(null, 95))
        summary.append(row)
    folds = pd.concat(folds, ignore_index=True)
    return folds, pd.DataFrame(summary)


def paired_differences(folds):
    """Fold-matched AUC differences. Folds overlap, so treat the SD as descriptive only."""
    wide = folds.pivot_table(index=["comparison", "repeat", "fold"], columns="input",
                             values="roc_auc")
    rows = []
    for a, b in (("metabolites", "clinical"), ("combined", "metabolites"), ("combined", "clinical")):
        if {a, b} <= set(wide.columns):
            d = (wide[a] - wide[b]).groupby("comparison")
            rows += [{"comparison": c, "difference": f"{a} - {b}", "mean": g.mean(),
                      "sd": g.std(), "folds_a_better": int((g > 0).sum()), "n_folds": len(g)}
                     for c, g in d]
    return pd.DataFrame(rows)


def oof_scores(pipeline_factory, X, y, splits):
    """Out-of-fold probability per patient for each repeat: array (repeats, n_samples)."""
    scores = np.full((len(splits) // N_SPLITS, len(y)), np.nan)
    for number, (train, test) in enumerate(splits):
        model = pipeline_factory().fit(X.iloc[train], y.iloc[train])
        scores[number // N_SPLITS, test] = model.predict_proba(X.iloc[test])[:, 1]
    if np.isnan(scores).any():
        raise RuntimeError("Every patient must be tested exactly once per repeat.")
    return scores


CONTRASTS = (("combined", "clinical"), ("metabolites", "clinical"), ("combined", "metabolites"))


def bootstrap_contrasts(y, scores, patient_ids, contrasts=CONTRASTS, n_boot=2000, seed=42):
    """Paired patient-level bootstrap of AUC differences between inputs.

    ``scores`` maps input name -> out-of-fold array (repeats, n). Each bootstrap sample
    resamples patients and recomputes every input's AUC (averaged over repeats) on the same
    patients, so the differences are paired. AUCs here pool the out-of-fold predictions of a
    repeat, so they differ slightly from the mean of fold AUCs in summary.csv.
    """
    y = np.asarray(y)
    groups = pd.Series(np.arange(len(y))).groupby(np.asarray(patient_ids)).indices
    keys = list(groups)

    def mean_auc(index):
        return {name: np.mean([roc_auc_score(y[index], s[r, index]) for r in range(s.shape[0])])
                for name, s in scores.items()}

    observed, rng, draws = mean_auc(np.arange(len(y))), np.random.default_rng(seed), []
    while len(draws) < n_boot:
        chosen = rng.integers(0, len(keys), len(keys))
        index = np.concatenate([groups[keys[i]] for i in chosen])
        if y[index].min() != y[index].max():
            draws.append(mean_auc(index))
    draws = pd.DataFrame(draws)
    rows = []
    for a, b in contrasts:
        difference = draws[a] - draws[b]
        rows.append({"contrast": f"{a} - {b}", "auc_a": observed[a], "auc_b": observed[b],
                     "difference": observed[a] - observed[b],
                     "ci_low": np.percentile(difference, 2.5),
                     "ci_high": np.percentile(difference, 97.5),
                     "n_boot": n_boot, "n_patients": len(keys)})
    return pd.DataFrame(rows)


def shuffle_metabolite_block(X, metabolites, seed):
    """Shuffle whole metabolite profiles across patients; clinical columns stay in place."""
    shuffled = X.copy()
    shuffled[metabolites] = X[metabolites].to_numpy()[np.random.default_rng(seed).permutation(len(X))]
    return shuffled


def _null_score_block(pipeline_factory, X, y, patient_ids, seed, repeats, random_state,
                      metabolites, baseline):
    """Combined-minus-clinical AUC when metabolites carry no information beyond chance."""
    shuffled = shuffle_metabolite_block(X, metabolites, seed)
    splits = make_splits(X, y, patient_ids, repeats, random_state)   # labels unchanged
    return fold_scores(pipeline_factory, shuffled, y, splits)["roc_auc"].mean() - baseline


def incremental_analysis(data, comparison, repeats, random_state, n_boot, n_permutations,
                         n_jobs, output_dir, n_estimators=300):
    """Bootstrap intervals for input contrasts and, optionally, the metabolite-block test."""
    ds = prepare_comparison_from_loaded_data(data, comparison)
    X = pd.concat([ds.X, clinical_frame(data["metadata"].loc[ds.X.index])], axis=1)
    y, patients, metabolites = ds.y, ds.patient_ids, list(ds.X.columns)
    splits = make_splits(X, y, patients, repeats, random_state)
    factory = {name: (lambda name=name: build_pipeline(name, metabolites, n_estimators, random_state))
               for name in INPUTS}
    scores = {name: oof_scores(factory[name], X, y, splits) for name in INPUTS}
    boot = bootstrap_contrasts(y, scores, patients, n_boot=n_boot, seed=random_state)
    boot.insert(0, "comparison", comparison)
    permutation = None
    if n_permutations > 0:
        if not patients.is_unique:
            raise ValueError("The metabolite-block permutation needs one row per patient.")
        folds = {name: fold_scores(factory[name], X, y, splits)["roc_auc"].mean()
                 for name in ("combined", "clinical")}
        observed = folds["combined"] - folds["clinical"]
        checkpoint = (Path(output_dir) / "permutations" / f"{comparison}_incremental_r{repeats}"
                      f"_s{random_state}_t{n_estimators}_{_fingerprint(X, y, patients)}.csv")
        null_function = partial(_null_score_block, metabolites=metabolites,
                                baseline=folds["clinical"])
        p, null = permutation_test(factory["combined"], X, y, patients, observed, n_permutations,
                                   repeats, random_state, n_jobs, checkpoint, null_function)
        permutation = {"comparison": comparison, "observed_difference": observed,
                       "n_permutations": len(null), "p_value": p, "null_mean": null.mean(),
                       "null_95th": np.percentile(null, 95)}
    return boot, permutation


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--comparisons", nargs="+", choices=COMPARISONS, default=list(COMPARISONS))
    p.add_argument("--inputs", nargs="+", choices=INPUTS, default=list(INPUTS))
    p.add_argument("--permutations", type=int, default=200, help="0 skips the permutation test")
    p.add_argument("--permute-inputs", nargs="+", choices=INPUTS, default=None,
                   help="inputs to permutation-test (default: all); fewer saves time")
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="bootstrap samples for the input contrasts (0 skips)")
    p.add_argument("--incremental-permutations", type=int, default=0,
                   help="metabolite-block permutations: combined vs clinical-only (0 skips)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="2 permutations, 1 repeat, 50 trees")
    a = p.parse_args()
    if a.smoke_test:
        a.permutations, a.repeats = 2, 1
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_metabolomics_data(DATA_PATH)
    results = [analyse(data, c, a.inputs, a.permutations, a.repeats, a.random_state, a.n_jobs,
                       OUTPUT_DIR, 50 if a.smoke_test else 300, a.permute_inputs)
               for c in a.comparisons]
    folds = pd.concat([r[0] for r in results], ignore_index=True)
    summary = pd.concat([r[1] for r in results], ignore_index=True)
    paired = paired_differences(folds)
    folds.to_csv(OUTPUT_DIR / "folds.csv", index=False)
    summary.round(4).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    paired.round(4).to_csv(OUTPUT_DIR / "paired_differences.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(); print(paired.round(3).to_string(index=False))
    if a.bootstrap > 0 or a.incremental_permutations > 0:
        extra = [incremental_analysis(data, c, a.repeats, a.random_state,
                                      a.bootstrap if a.bootstrap > 0 else 2, a.incremental_permutations,
                                      a.n_jobs, OUTPUT_DIR, 50 if a.smoke_test else 300)
                 for c in a.comparisons]
        if a.bootstrap > 0:
            boot = pd.concat([e[0] for e in extra], ignore_index=True)
            boot.round(4).to_csv(OUTPUT_DIR / "incremental_bootstrap.csv", index=False)
            print(); print(boot.round(3).to_string(index=False))
        rows = [e[1] for e in extra if e[1]]
        if rows:
            test = pd.DataFrame(rows)
            test.round(4).to_csv(OUTPUT_DIR / "incremental_permutation.csv", index=False)
            print(); print(test.round(3).to_string(index=False))


if __name__ == "__main__":
    main()