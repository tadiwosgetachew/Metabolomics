"""Permutation tests for SelectKBest models with nested k selection (RF, SVM, elastic net).

One job = one (comparison, model). Jobs run one after another, each with its own
checkpoint, so an interrupted run resumes and a finished one can be extended.

    python -m metabolomics.machine_learning.permutation_models --permutations 200
    python -m metabolomics.machine_learning.permutation_models --comparisons C_vs_H --models random_forest
    python -m metabolomics.machine_learning.permutation_models --permutations 1000   # extends to 1000

Design (pre-specified)
    models            random forest, RBF-SVM, elastic-net logistic regression; classifier
                      settings are fixed (see pipeline_settings.json)
    selection         SelectKBest (F-test) with k chosen by NESTED CV: on each outer training
                      fold, k in K_CANDIDATES is picked by 3-fold patient-grouped inner CV
                      (highest mean ROC AUC, ties to the smaller k) using that fold's training
                      patients only, then the pipeline is refitted on the whole training fold.
                      The k grid is a fixed round-number grid, not read from any result.
    outer cv          patient-grouped 5-fold x repeats (same splitting rule for every run)
    statistic         mean ROC AUC over outer test folds
    permutations      patient-level label shuffles. The observed labels and every shuffled
                      dataset go through the SAME function, so the whole nested procedure,
                      including the choice of k, is repeated under the null
    p-value           (1 + #null >= observed) / (1 + #permutations)
    correction        Holm across the six primary tests (p_holm); with 200 permutations the
                      smallest attainable Holm-adjusted p is about 0.03, with 1000 about 0.006.
                      p_holm is provisional until all six jobs are in the summary.
Checkpoints are written after each permutation (with --n-jobs 1), so at most one is lost.
Results go to results/permutation/nested_k_selection/. This is a simplified analysis of the
same models; the main run (run_machine_learning.py) uses 4 inner folds and its own k grid.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from metabolomics.data import load_metabolomics_data
from metabolomics.machine_learning.datasets import prepare_comparison_from_loaded_data
from metabolomics.machine_learning.input_comparison import (
    COMPARISONS, _fingerprint, make_splits, permutation_test)
from metabolomics.machine_learning.pipelines import build_classifier_pipeline
from metabolomics.validation.splitting import make_repeated_splits, permute_labels_by_patient

DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")
OUTPUT_DIR = Path("results/permutation")
MODELS = ("elastic_net", "svm", "random_forest")   # cheapest first
K_CANDIDATES = (5, 10, 15, 20, 30)
INNER_SPLITS = 3
FAMILY_SIZE = len(MODELS) * len(COMPARISONS)       # six primary tests for Holm


def holm_adjust(p_values, family_size=FAMILY_SIZE):
    """Holm step-down adjusted p-values for a family of ``family_size`` tests.

    Tests not yet run count as p = 1, so the result is conservative until the family is complete.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate((family_size - np.arange(len(p))) * p[order]))
    return adjusted


def describe_pipeline(pipeline, model, k, repeats, random_state):
    """Plain-data record of the pipeline, for pipeline_settings.json."""
    plain = (int, float, str, bool, type(None))
    classifier = pipeline.steps[-1][1]
    return {"model": model, "selection": "SelectKBest(f_classif), fitted inside each training fold",
            "k": k, "steps": [name for name, _ in pipeline.steps],
            "classifier": type(classifier).__name__,
            "classifier_settings": {key: value for key, value in classifier.get_params().items()
                                    if isinstance(value, plain)},
            "outer_splits": 5, "repeats": repeats, "random_state": random_state}


def save_settings(record, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = json.loads(path.read_text()) if path.exists() else {}
    table[f"{record['comparison']}_{record['model']}"] = record
    path.write_text(json.dumps(table, indent=2, default=str))


def _nested_cv_scores(X, y, patients, model, repeats, random_state, rf_trees):
    """Select k using inner patient-grouped CV and evaluate on outer folds."""
    outer_splits = make_splits(X, y, patients, repeats, random_state)
    rows = []
    for fold_number, (outer_train, outer_test) in enumerate(outer_splits, start=1):
        X_train = X.iloc[outer_train]
        y_train = y.iloc[outer_train]
        patients_train = patients.iloc[outer_train]
        X_test = X.iloc[outer_test]
        y_test = y.iloc[outer_test]

        # Inner folds are generated using only the outer training patients.
        inner_splits = make_repeated_splits(
            X_train, y_train, n_splits=INNER_SPLITS, n_repeats=1,
            random_state=random_state + fold_number, patient_ids=patients_train)

        candidates = sorted({min(k, X_train.shape[1]) for k in K_CANDIDATES})
        candidate_scores = {}
        for k in candidates:
            scores = []
            for inner_train, inner_valid in inner_splits:
                pipeline = build_classifier_pipeline(
                    n_features=X_train.shape[1], selection="select_k_best", k_features=k,
                    model=model, random_state=random_state, rf_n_estimators=rf_trees)
                pipeline.fit(X_train.iloc[inner_train], y_train.iloc[inner_train])
                X_valid = X_train.iloc[inner_valid]
                y_valid = y_train.iloc[inner_valid]
                if hasattr(pipeline, "predict_proba"):
                    predictions = pipeline.predict_proba(X_valid)[:, 1]
                else:
                    predictions = pipeline.decision_function(X_valid)
                scores.append(roc_auc_score(y_valid, predictions))
            candidate_scores[k] = float(np.mean(scores))

        # Highest inner-CV AUC wins; ties favour the smaller feature panel.
        best_k = max(candidates, key=lambda candidate: (candidate_scores[candidate], -candidate))

        # Refit the selected pipeline on the complete outer training fold.
        final_pipeline = build_classifier_pipeline(
            n_features=X_train.shape[1], selection="select_k_best", k_features=best_k,
            model=model, random_state=random_state, rf_n_estimators=rf_trees)
        final_pipeline.fit(X_train, y_train)
        if hasattr(final_pipeline, "predict_proba"):
            test_scores = final_pipeline.predict_proba(X_test)[:, 1]
        else:
            test_scores = final_pipeline.decision_function(X_test)

        rows.append({
            "repeat": (fold_number - 1) // 5 + 1,
            "fold": (fold_number - 1) % 5 + 1,
            "roc_auc": roc_auc_score(y_test, test_scores),
            "selected_k": best_k,
            "inner_best_auc": candidate_scores[best_k],
        })
    return pd.DataFrame(rows)


def _nested_null_score(_pipeline_factory, X, y, patients, seed, repeats, random_state, model, rf_trees):
    """Permute patient labels and repeat the complete nested-CV procedure."""
    shuffled_y = permute_labels_by_patient(y, patients, seed)
    folds = _nested_cv_scores(X=X, y=shuffled_y, patients=patients, model=model, repeats=repeats,
                              random_state=random_state, rf_trees=rf_trees)
    return folds["roc_auc"].mean()


def run_job(data, comparison, model, n_permutations, repeats, random_state, n_jobs,
            output_dir=OUTPUT_DIR, rf_trees=300):
    """Nested feature-selection CV with patient-level permutation testing."""
    ds = prepare_comparison_from_loaded_data(data, comparison)
    X, y, patients = ds.X, ds.y, ds.patient_ids

    record = describe_pipeline(
        build_classifier_pipeline(X.shape[1], "select_k_best", k_features=K_CANDIDATES[0],
                                  model=model, random_state=random_state, rf_n_estimators=rf_trees),
        model, "chosen by inner CV", repeats, random_state)
    record.update(
        comparison=comparison,
        selection="nested SelectKBest(f_classif); k chosen on the outer training fold only",
        k_candidates=list(K_CANDIDATES), inner_splits=INNER_SPLITS,
        inner_scoring="mean ROC AUC over inner folds", tie_break="smaller k",
        refit="selected pipeline refitted on the whole outer training fold",
        inner_split_seed="random_state + outer fold number")
    save_settings(record, Path(output_dir) / "pipeline_settings.json")

    # Observed data: inner CV selects k separately in every outer fold.
    folds = _nested_cv_scores(X=X, y=y, patients=patients, model=model, repeats=repeats,
                              random_state=random_state, rf_trees=rf_trees)
    observed = folds["roc_auc"].mean()
    fingerprint = _fingerprint(X, y, patients)
    checkpoint = (Path(output_dir) / "checkpoints"
                  / (f"{comparison}_{model}_nested_k{'-'.join(map(str, K_CANDIDATES))}"
                     f"_inner{INNER_SPLITS}_r{repeats}_s{random_state}_t{rf_trees}_{fingerprint}.csv"))

    # The existing permutation_test handles checkpointing and resumability.
    # Its custom null_score repeats the complete nested procedure.
    null_function = lambda factory, X_arg, y_arg, patients_arg, seed, reps, state: (
        _nested_null_score(factory, X_arg, y_arg, patients_arg, seed, reps, state, model, rf_trees))

    p_value, null = permutation_test(None, X, y, patients, observed, n_permutations, repeats,
                                     random_state, n_jobs, checkpoint, null_score=null_function)
    return {
        "comparison": comparison, "model": model, "selection": "nested_select_k_best",
        "k_candidates": ",".join(map(str, K_CANDIDATES)), "inner_splits": INNER_SPLITS,
        "n_samples": len(y), "n_folds": len(folds), "observed_auc": observed,
        "auc_sd": folds["roc_auc"].std(), "selected_k_mean": folds["selected_k"].mean(),
        "selected_k_distribution": json.dumps(folds["selected_k"].value_counts().sort_index().to_dict()),
        "n_permutations": len(null), "p_value": p_value, "null_mean": null.mean(),
        "null_95th": np.percentile(null, 95), "null_max": null.max(),
    }


def save_row(row, path):
    """Upsert one finished job so separate runs never overwrite each other."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(table):
        same = (table["comparison"] == row["comparison"]) & (table["model"] == row["model"])
        table = table[~same]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table["p_holm"] = holm_adjust(table["p_value"])
    table["holm_family_complete"] = len(table) == FAMILY_SIZE
    table.round(4).to_csv(path, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--comparisons", nargs="+", choices=COMPARISONS, default=list(COMPARISONS))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="2 permutations, 1 repeat, 30 trees")
    a = p.parse_args()
    if a.permutations < 1:
        p.error("--permutations must be at least 1.")
    if a.repeats < 1:
        p.error("--repeats must be at least 1.")
    if a.n_jobs != 1:
        print("Warning: sequential execution is recommended for this analysis.", flush=True)
    trees = 300
    if a.smoke_test:
        a.permutations, a.repeats, trees = 2, 1, 30

    data = load_metabolomics_data(DATA_PATH)
    # Keep the nested analysis separate from the earlier fixed-k results.
    output_dir = OUTPUT_DIR / "nested_k_selection"
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(model, comparison) for model in a.models for comparison in a.comparisons]
    for number, (model, comparison) in enumerate(jobs, 1):
        print(f"[{number}/{len(jobs)}] {comparison} {model} nested k selection ...", flush=True)
        row = run_job(data=data, comparison=comparison, model=model, n_permutations=a.permutations,
                      repeats=a.repeats, random_state=a.random_state, n_jobs=a.n_jobs,
                      output_dir=output_dir, rf_trees=trees)
        save_row(row, output_dir / "summary.csv")
        print(f"    AUC {row['observed_auc']:.3f}  selected k mean {row['selected_k_mean']:.1f}  "
              f"null mean {row['null_mean']:.3f}  p = {row['p_value']:.4f}  "
              f"({row['n_permutations']} permutations)", flush=True)

    summary = pd.read_csv(output_dir / "summary.csv")
    print()
    print(summary[["comparison", "model", "observed_auc", "selected_k_mean", "p_value", "p_holm"]]
          .to_string(index=False))
    if not summary["holm_family_complete"].all():
        print("Holm correction is provisional: not all six nested jobs are in summary.csv.")


if __name__ == "__main__":
    main()