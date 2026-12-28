
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

import metabolomics.machine_learning.signature_cv as signature_cv
from metabolomics.machine_learning.datasets import ComparisonDataset
from metabolomics.machine_learning.signatures import (
    EmptyBiologicalSignatureError,
)


@pytest.fixture
def synthetic_dataset():
    rng = np.random.default_rng(42)

    n_per_class = 30
    n_samples = 2 * n_per_class
    n_features = 8

    y = pd.Series(
        [0] * n_per_class + [1] * n_per_class,
        name="class_label",
    )

    X = pd.DataFrame(
        rng.lognormal(
            mean=1.0,
            sigma=0.5,
            size=(n_samples, n_features),
        ),
        columns=[f"metabolite_{i}" for i in range(n_features)],
    )

    X.loc[y == 1, "metabolite_0"] *= 2.5
    X.loc[y == 1, "metabolite_1"] *= 2.0

    X.index = pd.Index(
        [f"sample_{i:03d}" for i in range(n_samples)],
        name="sample_id",
    )
    y.index = X.index

    patient_ids = pd.Series(
        [f"patient_{i:03d}" for i in range(n_samples)],
        index=X.index,
        name="patient_id",
    )

    return ComparisonDataset(
        X=X,
        y=y,
        patient_ids=patient_ids,
        comparison="C_vs_H",
        positive_group="C",
        negative_group="H",
    )


def fake_signature_result(X_train, groups_train, **kwargs):
    """Return a deterministic one-feature signature for CV tests."""
    signature = pd.DataFrame(
        {
            "metabolite": ["metabolite_0"],
            "vip": [1.5],
            "pvalue_adj": [0.01],
        }
    )

    return SimpleNamespace(
        signature=signature,
        selected_features=["metabolite_0"],
        n_selected=1,
        is_empty=False,
    )


def test_signature_cv_returns_expected_results(
    synthetic_dataset,
    monkeypatch,
):
    monkeypatch.setattr(
        signature_cv,
        "select_biological_signature",
        fake_signature_result,
    )

    result = signature_cv.run_signature_cross_validation(
        dataset=synthetic_dataset,
        n_splits=3,
        n_repeats=1,
        random_state=42,
        rf_n_estimators=20,
    )

    assert isinstance(result, signature_cv.SignatureCVResult)
    assert result.n_outer_folds == 3
    assert result.n_valid_folds == 3
    assert result.n_empty_signature_folds == 0
    assert result.validation_coverage == 1.0

    assert len(result.fold_metrics) == 3
    assert set(result.fold_metrics["status"]) == {"completed"}
    assert len(result.predictions) == len(synthetic_dataset.X)

    assert set(result.predictions["y_true"].unique()) == {0, 1}
    assert result.predictions["probability_positive"].between(0, 1).all()

    assert set(result.feature_frequency["feature"]) == {"metabolite_0"}
    assert result.feature_frequency.iloc[0]["selected_folds"] == 3
    assert result.feature_frequency.iloc[0]["selection_frequency"] == 1.0

    assert len(result.fold_signatures) == 3
    assert len(result.summary) == 4
    assert set(result.summary["total_folds"]) == {3}
    assert set(result.summary["coverage"]) == {1.0}


def test_signature_cv_records_empty_folds_and_continues(
    synthetic_dataset,
    monkeypatch,
):
    call_count = {"value": 0}

    def signature_with_one_empty_fold(*args, **kwargs):
        call_count["value"] += 1

        if call_count["value"] == 1:
            return SimpleNamespace(
                signature=pd.DataFrame(
                    columns=["metabolite", "vip", "pvalue_adj"]
                ),
                selected_features=[],
                n_selected=0,
                is_empty=True,
            )

        return fake_signature_result(*args, **kwargs)

    monkeypatch.setattr(
        signature_cv,
        "select_biological_signature",
        signature_with_one_empty_fold,
    )

    result = signature_cv.run_signature_cross_validation(
        dataset=synthetic_dataset,
        n_splits=3,
        n_repeats=1,
        rf_n_estimators=20,
    )

    assert result.n_outer_folds == 3
    assert result.n_valid_folds == 2
    assert result.n_empty_signature_folds == 1
    assert result.validation_coverage == pytest.approx(2 / 3)

    assert result.fold_metrics.iloc[0]["status"] == "empty_signature"
    assert result.fold_metrics.iloc[0]["n_selected_features"] == 0
    assert result.fold_metrics.iloc[0]["roc_auc"] != result.fold_metrics.iloc[0]["roc_auc"]

    assert set(result.fold_metrics["status"]) == {
        "completed",
        "empty_signature",
    }

    assert len(result.predictions) < len(synthetic_dataset.X)

    assert result.feature_frequency.iloc[0]["selected_folds"] == 2
    assert result.feature_frequency.iloc[0]["selection_frequency"] == pytest.approx(
        2 / 3
    )

    assert set(result.summary["total_folds"]) == {3}
    assert set(result.summary["n_folds"]) == {2}
    assert np.allclose(result.summary["coverage"], 2 / 3)


def test_signature_cv_handles_all_empty_folds(
    synthetic_dataset,
    monkeypatch,
):
    def empty_signature(*args, **kwargs):
        return SimpleNamespace(
            signature=pd.DataFrame(
                columns=["metabolite", "vip", "pvalue_adj"]
            ),
            selected_features=[],
            n_selected=0,
            is_empty=True,
        )

    monkeypatch.setattr(
        signature_cv,
        "select_biological_signature",
        empty_signature,
    )

    result = signature_cv.run_signature_cross_validation(
        dataset=synthetic_dataset,
        n_splits=3,
        n_repeats=1,
    )

    assert result.n_outer_folds == 3
    assert result.n_valid_folds == 0
    assert result.n_empty_signature_folds == 3
    assert result.validation_coverage == 0.0

    assert result.predictions.empty
    assert result.feature_frequency.empty
    assert result.fold_signatures.empty

    assert set(result.fold_metrics["status"]) == {"empty_signature"}
    assert result.summary["mean"].isna().all()
    assert result.summary["std"].isna().all()
    assert (result.summary["n_folds"] == 0).all()
    assert (result.summary["total_folds"] == 3).all()
    assert (result.summary["coverage"] == 0.0).all()


def test_signature_cv_strict_policy_raises_on_empty_signature(
    synthetic_dataset,
    monkeypatch,
):
    def empty_signature(*args, **kwargs):
        raise EmptyBiologicalSignatureError(
            "No metabolites passed both criteria."
        )

    monkeypatch.setattr(
        signature_cv,
        "select_biological_signature",
        empty_signature,
    )

    with pytest.raises(
        EmptyBiologicalSignatureError,
        match="Outer fold 1 produced an empty biological signature",
    ):
        signature_cv.run_signature_cross_validation(
            dataset=synthetic_dataset,
            n_splits=3,
            n_repeats=1,
            rf_n_estimators=20,
            empty_signature_policy="raise",
        )


def test_signature_cv_rejects_invalid_empty_policy(synthetic_dataset):
    with pytest.raises(ValueError, match="empty_signature_policy"):
        signature_cv.run_signature_cross_validation(
            dataset=synthetic_dataset,
            empty_signature_policy="fallback",
        )


def test_signature_cv_rejects_invalid_split_count(synthetic_dataset):
    with pytest.raises(ValueError, match="n_splits"):
        signature_cv.run_signature_cross_validation(
            dataset=synthetic_dataset,
            n_splits=1,
        )


def test_signature_cv_rejects_invalid_dataset():
    with pytest.raises(TypeError, match="ComparisonDataset"):
        signature_cv.run_signature_cross_validation(
            dataset="not a dataset",
        )
