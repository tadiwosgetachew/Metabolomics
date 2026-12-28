"""Tests for patient-aware CV splitting and patient-level permutations."""

import numpy as np
import pandas as pd
import pytest

from metabolomics.validation.splitting import (
    make_repeated_splits,
    permute_labels_by_patient,
)


def test_grouped_splits_never_split_patient_between_train_and_test():
    index = [f"s{i}" for i in range(60)]
    X = pd.DataFrame(
        {"x": np.arange(60)},
        index=index,
    )

    # Three classes, each with 20 samples.
    y = np.repeat(["A", "B", "C"], 20)

    # Generate patient IDs independently within each class.
    # This guarantees that no patient belongs to multiple classes.
    patient_ids = pd.Series(
        [
            f"{class_label}_patient_{i // 3}"
            for class_label in ["A", "B", "C"]
            for i in range(20)
        ],
        index=X.index,
    )

    splits = make_repeated_splits(
        X,
        y,
        n_splits=4,
        n_repeats=2,
        random_state=42,
        patient_ids=patient_ids,
    )

    assert len(splits) == 8

    patient_array = patient_ids.to_numpy()
    all_classes = set(np.unique(y))

    for train_idx, test_idx in splits:
        train_patients = set(patient_array[train_idx])
        test_patients = set(patient_array[test_idx])

        # No patient may occur in both partitions.
        assert train_patients.isdisjoint(test_patients)

        # Every partition must contain all three classes.
        assert set(y[train_idx]) == all_classes
        assert set(y[test_idx]) == all_classes

def test_unique_patient_ids_use_valid_repeated_splits():
    X = pd.DataFrame({"x": np.arange(30)})
    y = np.repeat(["A", "B", "C"], 10)
    ids = pd.Series([f"p{i}" for i in range(30)], index=X.index)
    splits = make_repeated_splits(
        X, y, n_splits=5, n_repeats=3, random_state=42,
        patient_ids=ids,
    )
    assert len(splits) == 15


def test_patient_label_permutation_keeps_within_patient_labels_equal():
    index = [f"s{i}" for i in range(12)]
    patient_ids = pd.Series(
        [f"p{i // 2}" for i in range(12)], index=index
    )
    groups = pd.Series(
        np.repeat(["A", "A", "B", "B", "C", "C"], 2), index=index
    )

    shuffled = permute_labels_by_patient(groups, patient_ids, 123)

    frame = pd.DataFrame({
        "patient": patient_ids,
        "label": shuffled,
    })

    # Every sample belonging to the same patient must retain one label.
    assert (frame.groupby("patient")["label"].nunique() == 1).all()

    # The permutation must preserve the number of patients in each class.
    patient_label_counts = (
        frame.drop_duplicates("patient")["label"].value_counts().sort_index()
    )
    assert patient_label_counts.to_dict() == {"A": 2, "B": 2, "C": 2}


def test_patient_with_conflicting_labels_is_rejected():
    index = ["s1", "s2", "s3", "s4", "s5", "s6"]
    X = pd.DataFrame({"x": range(6)}, index=index)
    ids = pd.Series(["p1", "p1", "p2", "p3", "p4", "p5"], index=index)
    y = np.array(["A", "B", "A", "B", "A", "B"])
    with pytest.raises(ValueError, match="one consistent class label"):
        make_repeated_splits(
            X, y, n_splits=2, n_repeats=1, random_state=1,
            patient_ids=ids,
        )


def test_misaligned_patient_ids_are_rejected():
    X = pd.DataFrame({"x": range(6)}, index=list("abcdef"))
    y = np.array(["A", "A", "A", "B", "B", "B"])
    ids = pd.Series(range(6), index=list("fedcba"))
    with pytest.raises(ValueError, match="same index and order"):
        make_repeated_splits(X, y, n_splits=2, n_repeats=1, patient_ids=ids)



def test_grouped_splits_reject_insufficient_unique_patients_per_class():
    index = [f"s{i}" for i in range(24)]
    X = pd.DataFrame({"x": np.arange(24)}, index=index)

    # Each class has 12 samples, but only three independent patients.
    y = np.repeat(["A", "B"], 12)

    patient_ids = pd.Series(
        [
            f"{class_label}_patient_{i // 4}"
            for class_label in ["A", "B"]
            for i in range(12)
        ],
        index=X.index,
    )

    with pytest.raises(
        ValueError,
        match="at least n_splits unique patients",
    ):
        make_repeated_splits(
            X,
            y,
            n_splits=4,
            n_repeats=2,
            random_state=42,
            patient_ids=patient_ids,
        )
