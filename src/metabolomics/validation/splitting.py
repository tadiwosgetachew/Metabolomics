"""Shared patient-aware cross-validation and label-permutation utilities."""

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold


def validate_patient_ids(X, patient_ids=None):
    """Return aligned patient IDs; use sample index when IDs are omitted."""
    if patient_ids is None:
        return pd.Series(X.index.to_numpy(), index=X.index, name="patient_id")

    if not isinstance(patient_ids, pd.Series):
        raise TypeError("patient_ids must be a pandas Series.")
    if not patient_ids.index.is_unique:
        raise ValueError("patient_ids index must be unique.")
    if not patient_ids.index.equals(X.index):
        raise ValueError("patient_ids must have the same index and order as X.")
    if patient_ids.isna().any():
        raise ValueError("Patient IDs cannot be missing.")
    return patient_ids.copy()


def validate_patient_labels(groups, patient_ids):
    """Require every patient to have exactly one class label."""
    frame = pd.DataFrame({
        "patient_id": patient_ids.to_numpy(),
        "class_label": groups.to_numpy(),
    })
    labels_per_patient = frame.groupby("patient_id", dropna=False)[
        "class_label"
    ].nunique(dropna=False)
    inconsistent = labels_per_patient[labels_per_patient != 1]
    if not inconsistent.empty:
        examples = inconsistent.index.tolist()[:10]
        raise ValueError(
            "Each patient must have one consistent class label. "
            f"Inconsistent patient IDs include: {examples}"
        )


def make_repeated_splits(
    X,
    y,
    n_splits=5,
    n_repeats=10,
    random_state=42,
    patient_ids=None,
):
    """Generate repeated stratified folds without patient-level leakage.

    If patient IDs are unique, RepeatedStratifiedKFold is used. If patients
    have repeated samples, StratifiedGroupKFold keeps each patient wholly
    within one side of each train/test split.
    """
    y = np.asarray(y)
    if len(y) != len(X):
        raise ValueError("X and y must contain the same number of samples.")
    if pd.isna(y).any():
        raise ValueError("Class labels cannot be missing.")
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2.")
    if not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")
    if not isinstance(random_state, (int, np.integer)) or random_state < 0:
        raise ValueError("random_state must be a non-negative integer.")

    patient_ids = validate_patient_ids(X, patient_ids)
    labels = pd.Series(y, index=X.index)
    validate_patient_labels(labels, patient_ids)

    patient_counts = (
        pd.DataFrame({
            "class_label": labels.to_numpy(),
            "patient_id": patient_ids.to_numpy(),
        })
        .drop_duplicates()
        .groupby("class_label")["patient_id"]
        .nunique()
    )

    if patient_counts.empty or patient_counts.min() < n_splits:
        raise ValueError(
            "Every class must contain at least n_splits unique patients. "
            "Reduce n_splits or collect more independent patients."
        )

    unique_patients = patient_ids.nunique() == len(patient_ids)
    if unique_patients:
        splitter = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=int(random_state),
        )
        splits = list(splitter.split(np.zeros(len(y)), y))
    else:
        splits = []
        for repeat in range(n_repeats):
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=int(random_state) + repeat,
            )
            splits.extend(
                splitter.split(
                    np.zeros(len(y)),
                    y,
                    groups=patient_ids.to_numpy(),
                )
            )

    all_classes = set(pd.unique(y))
    patient_array = patient_ids.to_numpy()

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        train_classes = set(pd.unique(y[train_idx]))
        test_classes = set(pd.unique(y[test_idx]))
        if train_classes != all_classes or test_classes != all_classes:
            raise ValueError(
                f"Fold {fold_number} does not contain every class in both "
                "training and test partitions. Reduce n_splits or review "
                "the number and distribution of patients per class."
            )
        train_patients = set(patient_array[train_idx])
        test_patients = set(patient_array[test_idx])
        overlap = train_patients.intersection(test_patients)
        if overlap:
            raise RuntimeError(
                "Patient leakage detected between train and test folds."
            )

    return splits


def permute_labels_by_patient(groups, patient_ids, random_state):
    """Shuffle class labels between patients and expand back to samples.

    This preserves the patient as the exchangeability unit. All samples
    belonging to a patient receive the same permuted label.
    """
    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")
    if not isinstance(patient_ids, pd.Series):
        raise TypeError("patient_ids must be a pandas Series.")
    if not groups.index.equals(patient_ids.index):
        raise ValueError("groups and patient_ids indexes must match.")
    if groups.isna().any() or patient_ids.isna().any():
        raise ValueError("groups and patient_ids cannot contain missing values.")

    frame = pd.DataFrame({
        "patient_id": patient_ids.to_numpy(),
        "label": groups.to_numpy(),
    }, index=groups.index)
    validate_patient_labels(groups, patient_ids)

    patient_table = frame.drop_duplicates("patient_id").copy()
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(patient_table["label"].to_numpy())
    label_map = dict(zip(patient_table["patient_id"], shuffled))

    result = patient_ids.map(label_map)
    result.index = groups.index
    result.name = groups.name
    return result
