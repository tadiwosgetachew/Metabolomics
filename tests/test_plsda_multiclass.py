
import numpy as np
import pandas as pd
import pytest

from metabolomics.validation.plsda_multiclass import (
    validate_plsda_multiclass,
)


@pytest.fixture
def multiclass_data():
    rng = np.random.default_rng(42)

    n_per_class = 15
    classes = ["C", "H", "P"]
    frames = []
    labels = []

    for class_index, label in enumerate(classes):
        data = rng.normal(
            loc=class_index * 1.5,
            scale=1.0,
            size=(n_per_class, 8),
        )
        frames.append(data)
        labels.extend([label] * n_per_class)

    values = np.vstack(frames)

    X = pd.DataFrame(
        values,
        index=[f"sample_{i:03d}" for i in range(len(values))],
        columns=[f"metabolite_{i}" for i in range(values.shape[1])],
    )

    groups = pd.Series(labels, index=X.index, name="Groups")

    return X, groups


def test_multiclass_validation_returns_expected_classes(multiclass_data):
    X, groups = multiclass_data

    result = validate_plsda_multiclass(
        X,
        groups,
        n_components=2,
        n_splits=3,
        n_repeats=2,
        random_state=42,
    )

    assert result.classes == ["C", "H", "P"]
    assert len(result.predictions) == len(X)
    assert set(result.predictions["true_class"]) == {"C", "H", "P"}


def test_multiclass_predictions_have_one_prediction_per_repeat(
    multiclass_data,
):
    X, groups = multiclass_data

    result = validate_plsda_multiclass(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
        random_state=42,
    )

    assert (result.predictions["prediction_count"] == 2).all()


def test_multiclass_result_contains_metrics(multiclass_data):
    X, groups = multiclass_data

    result = validate_plsda_multiclass(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
    )

    expected = {
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_roc_auc_ovr",
        "weighted_roc_auc_ovr",
    }

    assert expected.issubset(set(result.fold_metrics.columns))
    assert expected.issubset(set(result.summary_metrics.index))


def test_multiclass_confusion_matrix_has_all_classes(multiclass_data):
    X, groups = multiclass_data

    result = validate_plsda_multiclass(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
    )

    assert result.confusion_matrix.shape == (3, 3)
    assert list(result.confusion_matrix.index) == ["C", "H", "P"]


def test_multiclass_roc_curves_exist_for_each_class(multiclass_data):
    X, groups = multiclass_data

    result = validate_plsda_multiclass(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
    )

    assert set(result.roc_curves) == {"C", "H", "P"}

    for curve in result.roc_curves.values():
        assert {
            "false_positive_rate",
            "true_positive_rate",
            "threshold",
        }.issubset(curve.columns)


def test_vip_stability_preserves_metabolite_names(multiclass_data):
    X, groups = multiclass_data

    result = validate_plsda_multiclass(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
    )

    assert set(result.vip_stability.index) == set(X.columns)
    assert "mean_vip" in result.vip_stability.columns
    assert "proportion_vip_above_1" in result.vip_stability.columns


def test_multiclass_validation_rejects_binary_data(multiclass_data):
    X, groups = multiclass_data
    binary_groups = groups[groups.isin(["C", "H"])]

    with pytest.raises(ValueError):
        validate_plsda_multiclass(
            X.loc[binary_groups.index],
            binary_groups,
            n_splits=3,
            n_repeats=1,
        )


def test_multiclass_validation_rejects_infinite_values(multiclass_data):
    X, groups = multiclass_data
    X = X.copy()
    X.iloc[0, 0] = np.inf

    with pytest.raises(ValueError):
        validate_plsda_multiclass(
            X,
            groups,
            n_splits=3,
            n_repeats=1,
        )


def test_multiclass_validation_allows_missing_values(multiclass_data):
    X, groups = multiclass_data
    X = X.copy()
    X.iloc[0, 0] = np.nan

    result = validate_plsda_multiclass(
        X,
        groups,
        n_splits=3,
        n_repeats=2,
    )

    assert result.predictions.shape[0] == len(X)
