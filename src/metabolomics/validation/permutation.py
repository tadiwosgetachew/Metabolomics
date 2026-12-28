"""Resumable patient-level permutation testing for binary/multiclass PLS-DA."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from metabolomics.validation.plsda_validation import (
    _cross_validate as _binary_cross_validate,
    _validate_inputs as _validate_binary_inputs,
)
from metabolomics.validation.plsda_multiclass import (
    _calculate_fold_metrics as _calculate_multiclass_fold_metrics,
    _fit_multiclass_fold,
    _validate_inputs as _validate_multiclass_inputs,
)
from metabolomics.validation.splitting import (
    make_repeated_splits, permute_labels_by_patient, validate_patient_ids,
)


@dataclass
class PermutationTestResult:
    """Results from a PLS-DA permutation test."""
    model_type: str
    observed_statistic: float
    permutation_results: pd.DataFrame
    pvalue: float
    n_permutations: int
    n_completed: int
    checkpoint_path: str | None


def _validate_permutation_settings(
    model_type, n_components, n_splits, n_repeats, n_permutations,
    random_state,
):
    if model_type not in {"binary", "multiclass"}:
        raise ValueError("model_type must be 'binary' or 'multiclass'.")
    for name, value in {
        "n_components": n_components, "n_splits": n_splits,
        "n_repeats": n_repeats, "n_permutations": n_permutations,
        "random_state": random_state,
    }.items():
        if not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
    if n_components < 1 or n_splits < 2 or n_repeats < 1:
        raise ValueError("Invalid component, fold, or repeat setting.")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1.")
    if random_state < 0:
        raise ValueError("random_state must be non-negative.")


def _data_fingerprint(X, groups, patient_ids):
    """Fingerprint data, labels, and patient grouping for safe resumption."""
    digest = hashlib.sha256()
    for obj in (X, groups, patient_ids):
        digest.update(
            pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes()
        )
    digest.update(repr(X.columns.tolist()).encode("utf-8"))
    digest.update(repr(X.dtypes.astype(str).tolist()).encode("utf-8"))
    return digest.hexdigest()


def _checkpoint_configuration(
    model_type, classes, n_components, n_splits, n_repeats,
    n_permutations, random_state, observed_statistic, data_fingerprint,
):
    return {
        "model_type": model_type,
        "classes": repr(list(classes)),
        "n_components": n_components,
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "n_permutations": n_permutations,
        "random_state": random_state,
        "observed_statistic": observed_statistic,
        "data_fingerprint": data_fingerprint,
    }


def _load_checkpoint(path, configuration, resume):
    if not path.exists():
        return []
    if not resume:
        raise FileExistsError(
            f"Checkpoint already exists: {path}. Set resume=True to continue."
        )
    existing = pd.read_csv(path)
    if existing.empty:
        return []
    for key, expected in configuration.items():
        if key not in existing.columns:
            raise ValueError(f"Checkpoint missing configuration field: {key}")
        actual = existing[key].iloc[0]
        if str(actual) != str(expected):
            raise ValueError(
                f"Checkpoint configuration mismatch for '{key}': "
                f"expected {expected!r}, found {actual!r}."
)
    required = {"permutation", "seed", "score"}
    if not required.issubset(existing.columns):
        raise ValueError("Checkpoint is missing required result columns.")
    numbers = existing["permutation"].astype(int).tolist()
    if len(numbers) != len(set(numbers)):
        raise ValueError("Checkpoint contains duplicate permutations.")
    if sorted(numbers) != list(range(1, len(numbers) + 1)):
        raise ValueError("Checkpoint permutation numbers must be consecutive.")
    if len(numbers) > configuration["n_permutations"]:
        raise ValueError("Checkpoint has more permutations than requested.")
    return existing.to_dict(orient="records")


def _binary_statistic(
    X, groups, classes, n_components, n_splits, n_repeats,
    random_state, patient_ids,
):
    metrics, _, _ = _binary_cross_validate(
        X=X, groups=groups, classes=classes,
        n_components=n_components, n_splits=n_splits,
        n_repeats=n_repeats, random_state=random_state,
        collect_vip=False, patient_ids=patient_ids,
    )
    return float(metrics["balanced_accuracy"].mean())


def _multiclass_statistic(
    X, groups, classes, n_components, n_splits, n_repeats,
    random_state, patient_ids,
):
    y = groups.to_numpy()
    values = X.to_numpy(dtype=float)
    splits = make_repeated_splits(
        X, y, n_splits, n_repeats, random_state, patient_ids
    )
    fold_scores = []
    for train_idx, test_idx in splits:
        response, _ = _fit_multiclass_fold(
            values[train_idx], y[train_idx], values[test_idx],
            classes, X.columns.tolist(), n_components,
        )
        predicted = np.asarray(classes, dtype=object)[
            np.argmax(response, axis=1)
        ]
        metrics = _calculate_multiclass_fold_metrics(
            y[test_idx], predicted, response, classes
        )
        fold_scores.append(metrics["balanced_accuracy"])
    return float(np.mean(fold_scores))


def _calculate_statistic(
    X, groups, model_type, classes, n_components, n_splits,
    n_repeats, random_state, patient_ids,
):
    if model_type == "binary":
        return _binary_statistic(
            X, groups, classes, n_components, n_splits, n_repeats,
            random_state, patient_ids,
        )
    return _multiclass_statistic(
        X, groups, classes, n_components, n_splits, n_repeats,
        random_state, patient_ids,
    )


def run_permutation_test(
    X, groups, model_type="binary", n_components=1, n_splits=5,
    n_repeats=10, n_permutations=1000, random_state=42,
    checkpoint_path=None, resume=True, patient_ids=None,
):
    """Run resumable patient-level label permutation testing.

    Each permutation shuffles one label per patient, then expands that
    label to all samples from that patient. CV and preprocessing are rerun
    for each permutation. The plus-one p-value correction is used.
    """
    _validate_permutation_settings(
        model_type, n_components, n_splits, n_repeats,
        n_permutations, random_state,
    )
    if not isinstance(X, pd.DataFrame) or not isinstance(groups, pd.Series):
        raise TypeError("X must be a DataFrame and groups must be a Series.")
    if not X.index.is_unique or not groups.index.is_unique:
        raise ValueError("X and groups indexes must be unique.")
    if not X.index.equals(groups.index):
        raise ValueError("X and groups must have identical indices.")
    patient_ids = validate_patient_ids(X, patient_ids)

    if model_type == "binary":
        classes = _validate_binary_inputs(
            X, groups, n_splits, n_repeats, n_components
        )
    else:
        _, classes = _validate_multiclass_inputs(
            X, groups, n_splits, n_repeats, n_components
        )

    observed = _calculate_statistic(
        X, groups, model_type, classes, n_components, n_splits,
        n_repeats, random_state, patient_ids,
    )
    fingerprint = _data_fingerprint(X, groups, patient_ids)
    configuration = _checkpoint_configuration(
        model_type, classes, n_components, n_splits, n_repeats,
        n_permutations, random_state, observed, fingerprint,
    )

    path = Path(checkpoint_path) if checkpoint_path is not None else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        completed_records = _load_checkpoint(path, configuration, resume)
    else:
        completed_records = []

    completed_numbers = {
        int(record["permutation"]) for record in completed_records
    }
    seed_sequences = np.random.SeedSequence(random_state).spawn(n_permutations)
    records = list(completed_records)

    for number in range(1, n_permutations + 1):
        if number in completed_numbers:
            continue
        seed = int(seed_sequences[number - 1].generate_state(1)[0])
        shuffled_groups = permute_labels_by_patient(
            groups, patient_ids, seed
        )
        score = _calculate_statistic(
            X, shuffled_groups, model_type, classes, n_components,
            n_splits, n_repeats, random_state, patient_ids,
        )
        record = {
            "permutation": number,
            "seed": seed,
            "score": score,
            **configuration,
        }
        records.append(record)
        if path is not None:
            pd.DataFrame([record]).to_csv(
                path, mode="a",
                header=not path.exists() or path.stat().st_size == 0,
                index=False,
            )

    results = pd.DataFrame(records).sort_values(
        "permutation"
    ).reset_index(drop=True)
    scores = results["score"].to_numpy(dtype=float)
    pvalue = (1 + np.sum(scores >= observed)) / (len(scores) + 1)

    return PermutationTestResult(
        model_type=model_type,
        observed_statistic=float(observed),
        permutation_results=results,
        pvalue=float(pvalue),
        n_permutations=n_permutations,
        n_completed=len(results),
        checkpoint_path=str(path) if path is not None else None,
    )
