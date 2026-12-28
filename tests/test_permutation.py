
"""Tests for binary and multiclass PLS-DA permutation testing."""

import numpy as np
import pandas as pd
import pytest

from metabolomics.validation.permutation import run_permutation_test


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(42)
    n_per_group = 20
    X = pd.DataFrame(
        rng.normal(size=(2 * n_per_group, 8)),
        columns=[f"metabolite_{i}" for i in range(8)],
        index=[f"sample_{i}" for i in range(2 * n_per_group)],
    )
    X.iloc[:n_per_group, 0] += 1.5

    groups = pd.Series(
        ["C"] * n_per_group + ["H"] * n_per_group,
        index=X.index,
        name="Groups",
    )
    return X, groups


@pytest.fixture
def multiclass_data():
    rng = np.random.default_rng(42)
    n_per_group = 15
    labels = ["C", "H", "P"]
    y = np.repeat(labels, n_per_group)

    X = pd.DataFrame(
        rng.normal(size=(len(y), 8)),
        columns=[f"metabolite_{i}" for i in range(8)],
        index=[f"sample_{i}" for i in range(len(y))],
    )

    X.loc[y == "C", "metabolite_0"] += 1.5
    X.loc[y == "H", "metabolite_1"] += 1.5
    X.loc[y == "P", "metabolite_2"] += 1.5

    groups = pd.Series(y, index=X.index, name="Groups")
    return X, groups


def test_binary_permutation_returns_expected_results(binary_data):
    X, groups = binary_data

    result = run_permutation_test(
        X,
        groups,
        model_type="binary",
        n_components=1,
        n_splits=3,
        n_repeats=2,
        n_permutations=3,
        random_state=42,
    )

    assert result.model_type == "binary"
    assert 0 <= result.observed_statistic <= 1
    assert 0 < result.pvalue <= 1
    assert result.n_completed == 3
    assert len(result.permutation_results) == 3


def test_multiclass_permutation_returns_expected_results(multiclass_data):
    X, groups = multiclass_data

    result = run_permutation_test(
        X,
        groups,
        model_type="multiclass",
        n_components=1,
        n_splits=3,
        n_repeats=2,
        n_permutations=3,
        random_state=42,
    )

    assert result.model_type == "multiclass"
    assert 0 <= result.observed_statistic <= 1
    assert 0 < result.pvalue <= 1
    assert result.n_completed == 3


def test_permutation_results_are_reproducible(binary_data):
    X, groups = binary_data

    kwargs = {
        "model_type": "binary",
        "n_components": 1,
        "n_splits": 3,
        "n_repeats": 2,
        "n_permutations": 3,
        "random_state": 42,
    }

    first = run_permutation_test(X, groups, **kwargs)
    second = run_permutation_test(X, groups, **kwargs)

    assert first.observed_statistic == second.observed_statistic
    np.testing.assert_array_equal(
        first.permutation_results["score"],
        second.permutation_results["score"],
    )
    assert first.pvalue == second.pvalue


def test_checkpoint_is_created_and_resumed(binary_data, tmp_path):
    X, groups = binary_data
    checkpoint = tmp_path / "permutation_checkpoint.csv"

    kwargs = {
        "model_type": "binary",
        "n_components": 1,
        "n_splits": 3,
        "n_repeats": 2,
        "n_permutations": 3,
        "random_state": 42,
        "checkpoint_path": checkpoint,
    }

    first = run_permutation_test(X, groups, **kwargs)

    assert checkpoint.exists()
    assert first.n_completed == 3

    resumed = run_permutation_test(
        X,
        groups,
        **kwargs,
        resume=True,
    )

    assert resumed.n_completed == 3
    np.testing.assert_array_equal(
        first.permutation_results["score"],
        resumed.permutation_results["score"],
    )


def test_checkpoint_rejects_incompatible_settings(binary_data, tmp_path):
    X, groups = binary_data
    checkpoint = tmp_path / "permutation_checkpoint.csv"

    run_permutation_test(
        X,
        groups,
        model_type="binary",
        n_components=1,
        n_splits=3,
        n_repeats=2,
        n_permutations=3,
        random_state=42,
        checkpoint_path=checkpoint,
    )

    with pytest.raises(ValueError, match="configuration mismatch"):
        run_permutation_test(
            X,
            groups,
            model_type="binary",
            n_components=2,
            n_splits=3,
            n_repeats=2,
            n_permutations=3,
            random_state=42,
            checkpoint_path=checkpoint,
        )


def test_invalid_model_type_is_rejected(binary_data):
    X, groups = binary_data

    with pytest.raises(ValueError, match="model_type"):
        run_permutation_test(
            X,
            groups,
            model_type="invalid",
            n_permutations=2,
        )


def test_interrupted_permutation_run_resumes_correctly(
    binary_data, tmp_path, monkeypatch
):
    import metabolomics.validation.permutation as permutation_module

    X, groups = binary_data
    checkpoint = tmp_path / "interrupted_checkpoint.csv"

    original_statistic = permutation_module._binary_statistic
    call_count = 0

    def interrupt_after_first_permutation(*args, **kwargs):
        nonlocal call_count
        call_count += 1

        # Call 1: observed statistic.
        # Call 2: first permutation.
        # Call 3: second permutation - simulate interruption.
        if call_count == 3:
            raise RuntimeError("Simulated interruption.")

        return original_statistic(*args, **kwargs)

    monkeypatch.setattr(
        permutation_module,
        "_binary_statistic",
        interrupt_after_first_permutation,
    )

    kwargs = {
        "model_type": "binary",
        "n_components": 1,
        "n_splits": 3,
        "n_repeats": 2,
        "n_permutations": 3,
        "random_state": 42,
        "checkpoint_path": checkpoint,
    }

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        run_permutation_test(X, groups, **kwargs)

    saved = pd.read_csv(checkpoint)

    assert len(saved) == 1
    assert saved["permutation"].tolist() == [1]

    # Restore the original implementation and resume.
    monkeypatch.setattr(
        permutation_module,
        "_binary_statistic",
        original_statistic,
    )

    resumed = run_permutation_test(
        X, groups, **kwargs, resume=True
    )

    # Compare against a fresh, uninterrupted run.
    fresh = run_permutation_test(
        X,
        groups,
        model_type="binary",
        n_components=1,
        n_splits=3,
        n_repeats=2,
        n_permutations=3,
        random_state=42,
    )

    assert resumed.n_completed == 3

    np.testing.assert_array_equal(
        resumed.permutation_results["score"],
        fresh.permutation_results["score"],
    )

    assert resumed.pvalue == fresh.pvalue
