
"""Nested, patient-aware cross-validation for metabolomics classifiers.

Operating thresholds are selected from a patient-independent calibration
subset of each outer-training fold. The calibrated model is applied
unchanged to the corresponding outer-test fold.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV

from ..validation.splitting import make_repeated_splits
from .datasets import ComparisonDataset
from .pipelines import (
    VALID_MODELS,
    VALID_STRATEGIES,
    build_classifier_pipeline,
    get_selected_feature_names,
)


@dataclass
class NestedCVResult:
    """Results from a nested cross-validation experiment."""

    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    feature_frequency: pd.DataFrame
    best_parameters: pd.DataFrame
    summary: pd.DataFrame

    @property
    def n_outer_folds(self) -> int:
        return len(self.fold_metrics)


# Legacy panel sizes retained for backwards compatibility.
NARROW_PANEL_SIZES = {
    "C_vs_H": 15,
    "C_vs_P": 20,
}

# A single patient-aware split of outer-training data is used to reserve
# approximately 20% of its patients for operating-threshold calibration.
CALIBRATION_SPLITS = 5


MODEL_PARAMETER_GRIDS = {
    "random_forest": {},
    "svm": {
        "classifier__C": [0.1, 1, 10],
    },
    "elastic_net": {
        "classifier__C": [0.01, 0.1, 1],
        "classifier__l1_ratio": [0.2, 0.8],
    },
}


def _unique_integers(values: list[int]) -> list[int]:
    """Return sorted unique positive integers."""
    return sorted({
        int(value)
        for value in values
        if int(value) >= 1
    })


def _default_parameter_grid(
    selection: str,
    n_features: int,
    comparison: str,
) -> list[dict]:
    """Build feasible, comparison-specific inner-CV candidates."""
    if n_features < 1:
        raise ValueError("n_features must be positive.")

    if comparison == "C_vs_H":
        k_candidates = [20, 30, 40, 50]
        rfe_candidates = [5, 10, 15, 20]

    elif comparison == "C_vs_P":
        k_candidates = [10, 15, 22, 30]
        rfe_candidates = [5, 8, 10, 15]

    else:
        k_candidates = [10, 20, 40]
        rfe_candidates = [5, 10, 15]

    k_values = _unique_integers([
        min(value, n_features)
        for value in k_candidates
    ])

    rfe_values = _unique_integers([
        min(value, n_features)
        for value in rfe_candidates
    ])

    if selection == "all_features":
        return [{}]

    if selection == "narrow_panel":
        if comparison not in NARROW_PANEL_SIZES:
            raise ValueError(
                f"No narrow panel size for {comparison!r}."
            )

        size = min(
            NARROW_PANEL_SIZES[comparison],
            n_features,
        )

        return [{"select_k_best__k": [size]}]

    if selection == "select_k_best":
        return [{
            "select_k_best__k": k_values,
        }]

    if selection == "rfe":
        return [{
            "rfe__n_features_to_select": rfe_values,
        }]

    if selection == "select_k_best_rfe":
        candidates = []

        for k in k_values:
            feasible_rfe_values = [
                value
                for value in rfe_values
                if value <= k
            ]

            if feasible_rfe_values:
                candidates.append({
                    "select_k_best__k": [k],
                    "rfe__n_features_to_select": feasible_rfe_values,
                })

        if candidates:
            return candidates

    raise ValueError(
        "Could not construct a feasible parameter grid for "
        f"selection={selection!r} and n_features={n_features}."
    )


def _combine_parameter_grids(
    selection_grid: list[dict],
    model_grid: dict,
    custom_grid: dict | list[dict] | None = None,
) -> list[dict]:
    """Combine selection, model, and optional custom search parameters.

    Explicit custom values override defaults for the same parameter.
    """
    if custom_grid is None:
        custom_candidates = [{}]

    elif isinstance(custom_grid, dict):
        custom_candidates = [custom_grid]

    elif isinstance(custom_grid, list) and custom_grid:
        if not all(isinstance(item, dict) for item in custom_grid):
            raise TypeError(
                "Every custom parameter-grid candidate must be a dictionary."
            )
        custom_candidates = custom_grid

    else:
        raise ValueError(
            "param_grid must be a dictionary or a non-empty list of "
            "dictionaries."
        )

    combined = []

    for selection_candidate in selection_grid:
        for custom_candidate in custom_candidates:
            candidate = {
                **selection_candidate,
                **model_grid,
                **custom_candidate,
            }
            combined.append(candidate)

    return combined


def _validate_split_patient_independence(
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    patient_ids: pd.Series,
) -> None:
    """Ensure no patient appears in both sides of a split."""
    train_patients = set(
        patient_ids.iloc[train_indices].astype(str)
    )
    test_patients = set(
        patient_ids.iloc[test_indices].astype(str)
    )

    overlap = train_patients.intersection(test_patients)

    if overlap:
        raise RuntimeError(
            "Patient leakage detected: patient IDs occur in both "
            "training and test partitions."
        )


def _make_splits(
    X: pd.DataFrame,
    y: pd.Series,
    patient_ids: pd.Series,
    n_splits: int,
    n_repeats: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate and verify patient-aware cross-validation splits."""
    splits = list(
        make_repeated_splits(
            X,
            y,
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state,
            patient_ids=patient_ids,
        )
    )

    if not splits:
        raise ValueError(
            "The splitting function returned no CV splits."
        )

    for train_indices, test_indices in splits:
        train_indices = np.asarray(train_indices, dtype=int)
        test_indices = np.asarray(test_indices, dtype=int)

        if len(train_indices) == 0 or len(test_indices) == 0:
            raise ValueError(
                "A CV split contains an empty partition."
            )

        _validate_split_patient_independence(
            train_indices,
            test_indices,
            patient_ids,
        )

    return splits


def _select_threshold_for_sensitivity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_sensitivity: float,
) -> dict[str, float | bool]:
    """Select the highest threshold achieving target sensitivity.

    Predictions are positive when score >= threshold.

    The calibration labels are used only for this threshold-selection
    step. The outer-test labels must never be passed to this function.

    Because the minimum observed calibration score classifies every
    calibration sample as positive, a valid target in (0, 1] is
    achievable when both classes and finite scores are present.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError(
            "Calibration labels and scores must be one-dimensional."
        )

    if len(y_true) != len(y_score):
        raise ValueError(
            "Calibration labels and scores must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Calibration data cannot be empty."
        )

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError(
            "Calibration data must contain both binary classes 0 and 1."
        )

    if not np.isfinite(y_score).all():
        raise ValueError(
            "Calibration scores must all be finite."
        )

    if (
        not isinstance(target_sensitivity, (int, float))
        or isinstance(target_sensitivity, bool)
        or not np.isfinite(target_sensitivity)
        or not 0 < target_sensitivity <= 1
    ):
        raise ValueError(
            "target_sensitivity must be a finite number greater "
            "than 0 and less than or equal to 1."
        )

    positive_count = int(np.sum(y_true == 1))
    negative_count = int(np.sum(y_true == 0))

    candidate_thresholds = np.unique(y_score)

    eligible_candidates = []

    for threshold in candidate_thresholds:
        predicted = (y_score >= threshold).astype(int)

        true_positive = int(
            np.sum((y_true == 1) & (predicted == 1))
        )
        true_negative = int(
            np.sum((y_true == 0) & (predicted == 0))
        )

        sensitivity = true_positive / positive_count
        specificity = true_negative / negative_count

        if sensitivity >= target_sensitivity:
            eligible_candidates.append({
                "threshold": float(threshold),
                "calibration_sensitivity": float(sensitivity),
                "calibration_specificity": float(specificity),
            })

    if not eligible_candidates:
        raise RuntimeError(
            "No calibration threshold achieved the requested "
            "sensitivity. Check calibration scores and labels."
        )

    # The largest eligible threshold maximizes specificity under the
    # required sensitivity constraint for the observed calibration data.
    selected = max(
        eligible_candidates,
        key=lambda item: item["threshold"],
    )

    return {
        **selected,
        "target_sensitivity": float(target_sensitivity),
        "target_sensitivity_met": True,
    }


def _get_positive_scores(
    fitted_model,
    X: pd.DataFrame,
    model: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return class-1 scores, probabilities, and score type.

    SVM scores are decision-function margins, not probabilities.
    Random Forest and Elastic Net scores are class-1 probabilities.
    """
    classifier = fitted_model.named_steps["classifier"]
    classes = np.asarray(classifier.classes_)

    positive_class_indices = np.flatnonzero(classes == 1)

    if len(positive_class_indices) != 1:
        raise RuntimeError(
            "The fitted classifier does not expose class 1 exactly once."
        )

    if model == "svm":
        if len(classes) != 2 or classes[1] != 1:
            raise RuntimeError(
                "SVM class ordering is incompatible with "
                "the expected positive class 1."
            )

        scores = np.asarray(
            fitted_model.decision_function(X),
            dtype=float,
        )

        probabilities = np.full(
            len(X),
            np.nan,
            dtype=float,
        )

        score_type = "decision_function"

    else:
        probabilities_all = fitted_model.predict_proba(X)

        probabilities = np.asarray(
            probabilities_all[:, positive_class_indices[0]],
            dtype=float,
        )

        scores = probabilities.copy()
        score_type = "probability"

    if len(scores) != len(X):
        raise RuntimeError(
            "The classifier returned an unexpected number of scores."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "The classifier returned non-finite prediction scores."
        )

    return scores, probabilities, score_type


def _calculate_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Calculate binary metrics using class 1 as the positive class.

    y_score may contain probabilities or uncalibrated decision scores.
    ROC-AUC and average precision accept either type of continuous score.
    """
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else np.nan
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else np.nan
    )

    negative_predictive_value = (
        tn / (tn + fn)
        if (tn + fn) > 0
        else np.nan
    )

    f1_denominator = 2 * tp + fp + fn

    f1 = (
        2 * tp / f1_denominator
        if f1_denominator > 0
        else np.nan
    )

    return {
        "roc_auc": float(
            roc_auc_score(y_true, y_score)
        ),
        "average_precision": float(
            average_precision_score(y_true, y_score)
        ),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "npv": float(negative_predictive_value),
        "f1_score": float(f1),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
    }


def _summarize_metrics(
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize outer-fold metrics using mean, SD, and coverage."""
    if fold_metrics.empty:
        raise ValueError(
            "No outer-fold results were recorded. "
            "Cross-validation could not produce a valid summary."
        )

    metric_columns = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "npv",
        "f1_score",
        "mcc",
    ]

    total_folds = len(fold_metrics)
    rows = []

    for metric in metric_columns:
        values = pd.to_numeric(
            fold_metrics[metric],
            errors="coerce",
        )

        valid_values = values.dropna()
        n_valid = len(valid_values)

        rows.append({
            "metric": metric,
            "mean": (
                float(valid_values.mean())
                if n_valid > 0
                else np.nan
            ),
            "std": (
                float(valid_values.std(ddof=1))
                if n_valid > 1
                else np.nan
            ),
            "n_folds": n_valid,
            "total_folds": total_folds,
            "coverage": n_valid / total_folds,
        })

    return pd.DataFrame(rows)


def run_nested_cross_validation(
    dataset: ComparisonDataset,
    selection: str,
    n_outer_splits: int = 5,
    n_outer_repeats: int = 3,
    n_inner_splits: int = 4,
    random_state: int = 42,
    param_grid: dict | list[dict] | None = None,
    scoring: str = "roc_auc",
    n_jobs: int = 1,
    rf_n_estimators: int = 300,
    rfe_n_estimators: int = 100,
    rfe_step: int = 3,
    model: str = "random_forest",
    target_sensitivity: float = 0.90,
    n_calibration_splits: int = CALIBRATION_SPLITS,
) -> NestedCVResult:

    """Run nested patient-aware CV with calibrated operating thresholds.

    For each outer fold:

    1. Reserve a patient-independent calibration subset from the
       outer-training partition.
    2. Tune the model using inner CV on the remaining model-training data.
    3. Fit the best model on the model-training partition.
    4. Select the operating threshold from calibration scores and labels.
    5. Apply the unchanged fitted model and threshold to the outer test.

    Calibration observations are excluded from model fitting and inner
    hyperparameter tuning. The outer-test partition is excluded from
    both model fitting and threshold selection.

    For SVM, positive_score contains the raw decision-function margin.
    For Random Forest and Elastic Net, positive_score contains the
    predicted probability for class 1.
    """
    if not isinstance(dataset, ComparisonDataset):
        raise TypeError(
            "dataset must be a ComparisonDataset."
        )

    if selection not in VALID_STRATEGIES:
        raise ValueError(
            f"Unsupported selection strategy: {selection!r}"
        )

    if model not in VALID_MODELS:
        raise ValueError(
            f"Unsupported model: {model!r}"
        )

    if model != "random_forest" and selection in {
        "rfe",
        "select_k_best_rfe",
    }:
        raise ValueError(
            "RFE-based strategies are only supported with random_forest."
        )

    for name, value in {
        "n_outer_splits": n_outer_splits,
        "n_outer_repeats": n_outer_repeats,
        "n_inner_splits": n_inner_splits,
        "n_calibration_splits": n_calibration_splits,
        "n_jobs": n_jobs,
    }.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(
                f"{name} must be an integer."
            )

    if n_outer_splits < 2:
        raise ValueError(
            "n_outer_splits must be at least 2."
        )

    if n_outer_repeats < 1:
        raise ValueError(
            "n_outer_repeats must be at least 1."
        )

    if n_inner_splits < 2:
        raise ValueError(
            "n_inner_splits must be at least 2."
        )

    if n_calibration_splits < 2:
        raise ValueError(
            "n_calibration_splits must be at least 2."
        )

    if n_jobs == 0:
        raise ValueError(
            "n_jobs cannot be zero."
        )

    if not isinstance(random_state, int) or random_state < 0:
        raise ValueError(
            "random_state must be a non-negative integer."
        )

    if (
        not isinstance(target_sensitivity, (int, float))
        or isinstance(target_sensitivity, bool)
        or not np.isfinite(target_sensitivity)
        or not 0 < target_sensitivity <= 1
    ):
        raise ValueError(
            "target_sensitivity must be a finite number greater "
            "than 0 and less than or equal to 1."
        )

    X = dataset.X.copy()
    y = dataset.y.copy()
    patient_ids = dataset.patient_ids.copy()

    if not X.index.equals(y.index):
        raise ValueError(
            "X and y indexes must match exactly."
        )

    if not X.index.equals(patient_ids.index):
        raise ValueError(
            "X and patient_ids indexes must match exactly."
        )

    if set(pd.unique(y)) != {0, 1}:
        raise ValueError(
            "Nested CV requires binary labels encoded as 0 and 1."
        )

    selection_grid = _default_parameter_grid(
        selection=selection,
        n_features=X.shape[1],
        comparison=dataset.comparison,
    )

    search_grid = _combine_parameter_grids(
        selection_grid=selection_grid,
        model_grid=MODEL_PARAMETER_GRIDS[model],
        custom_grid=param_grid,
    )

    outer_splits = _make_splits(
        X=X,
        y=y,
        patient_ids=patient_ids,
        n_splits=n_outer_splits,
        n_repeats=n_outer_repeats,
        random_state=random_state,
    )

    fold_records = []
    prediction_records = []
    parameter_records = []
    selected_feature_counts: Counter = Counter()

    for fold_number, (train_indices, test_indices) in enumerate(
        outer_splits,
        start=1,
    ):
        X_outer_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]

        y_outer_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        patients_outer_train = patient_ids.iloc[train_indices]
        patients_test = patient_ids.iloc[test_indices]

        # Reserve one patient-independent calibration partition.
        calibration_splits = _make_splits(
            X=X_outer_train,
            y=y_outer_train,
            patient_ids=patients_outer_train,
            n_splits=n_calibration_splits,
            n_repeats=1,
            random_state=random_state + 10_000 + fold_number,
        )

        model_train_indices, calibration_indices = (
            calibration_splits[0]
        )

        X_model_train = X_outer_train.iloc[model_train_indices]
        X_calibration = X_outer_train.iloc[calibration_indices]

        y_model_train = y_outer_train.iloc[model_train_indices]
        y_calibration = y_outer_train.iloc[calibration_indices]

        patients_model_train = (
            patients_outer_train.iloc[model_train_indices]
        )
        patients_calibration = (
            patients_outer_train.iloc[calibration_indices]
        )

        # Explicitly verify separation of model-training and calibration.
        _validate_split_patient_independence(
            model_train_indices,
            calibration_indices,
            patients_outer_train,
        )

        # Inner CV operates only on the model-training partition.
        inner_splits = _make_splits(
            X=X_model_train,
            y=y_model_train,
            patient_ids=patients_model_train,
            n_splits=n_inner_splits,
            n_repeats=1,
            random_state=random_state + fold_number,
        )

        initial_k = None
        initial_rfe = None

        if selection in {
            "select_k_best",
            "select_k_best_rfe",
            "narrow_panel",
        }:
            initial_k = min(5, X.shape[1])

        if selection in {
            "rfe",
            "select_k_best_rfe",
        }:
            available_features = (
                initial_k
                if selection == "select_k_best_rfe"
                else X.shape[1]
            )
            initial_rfe = min(3, available_features)

        pipeline = build_classifier_pipeline(
            n_features=X.shape[1],
            selection=selection,
            k_features=initial_k,
            n_features_to_select=initial_rfe,
            random_state=random_state + fold_number,
            rf_n_estimators=rf_n_estimators,
            rfe_n_estimators=rfe_n_estimators,
            rfe_step=rfe_step,
            model=model,
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=search_grid,
            scoring=scoring,
            cv=inner_splits,
            refit=True,
            n_jobs=n_jobs,
            error_score="raise",
            return_train_score=False,
        )

        search.fit(X_model_train, y_model_train)

        best_model = search.best_estimator_

        # Select the operating threshold using calibration data only.
        calibration_scores, _, calibration_score_type = (
            _get_positive_scores(
                fitted_model=best_model,
                X=X_calibration,
                model=model,
            )
        )

        threshold_result = _select_threshold_for_sensitivity(
            y_true=y_calibration.to_numpy(),
            y_score=calibration_scores,
            target_sensitivity=target_sensitivity,
        )

        decision_threshold = float(
            threshold_result["threshold"]
        )

        # Apply the unchanged model and calibration-derived threshold
        # to the untouched outer-test partition.
        positive_scores, positive_probabilities, score_type = (
            _get_positive_scores(
                fitted_model=best_model,
                X=X_test,
                model=model,
            )
        )

        if score_type != calibration_score_type:
            raise RuntimeError(
                "Calibration and outer-test score types do not match."
            )

        predictions = (
            positive_scores >= decision_threshold
        ).astype(int)

        metrics = _calculate_binary_metrics(
            y_true=y_test.to_numpy(),
            y_pred=predictions,
            y_score=positive_scores,
        )

        selected_features = get_selected_feature_names(
            best_model,
            X.columns,
        )

        # All-features is not a feature-selection procedure.
        # Do not count its inclusion as selection stability.
        if selection != "all_features":
            selected_feature_counts.update(selected_features)

        repeat_number = (
            (fold_number - 1) // n_outer_splits
        ) + 1

        fold_in_repeat = (
            (fold_number - 1) % n_outer_splits
        ) + 1

        fold_records.append({
            "fold": fold_number,
            "repeat": repeat_number,
            "fold_in_repeat": fold_in_repeat,

            # Original outer-training and outer-test sizes.
            "n_train_samples": len(train_indices),
            "n_test_samples": len(test_indices),
            "n_train_patients": patients_outer_train.nunique(),
            "n_test_patients": patients_test.nunique(),

            # Actual model-fitting and calibration sizes.
            "n_model_train_samples": len(model_train_indices),
            "n_model_train_patients": patients_model_train.nunique(),
            "n_calibration_samples": len(calibration_indices),
            "n_calibration_patients": patients_calibration.nunique(),
            "n_calibration_positive": int(
                np.sum(y_calibration.to_numpy() == 1)
            ),
            "n_calibration_negative": int(
                np.sum(y_calibration.to_numpy() == 0)
            ),

            "inner_best_score": float(search.best_score_),
            "n_selected_features": len(selected_features),

            # Calibration-derived operating threshold and provenance.
            "decision_threshold": decision_threshold,
            "target_sensitivity": float(target_sensitivity),
            "calibration_sensitivity": float(
                threshold_result["calibration_sensitivity"]
            ),
            "calibration_specificity": float(
                threshold_result["calibration_specificity"]
            ),
            "target_sensitivity_met": bool(
                threshold_result["target_sensitivity_met"]
            ),
            "score_type": score_type,

            **metrics,
        })

        parameter_records.append({
            "fold": fold_number,
            "repeat": repeat_number,
            "best_params": dict(search.best_params_),
        })

        for (
            sample_id,
            patient_id,
            actual,
            predicted,
            probability,
            score,
        ) in zip(
            X_test.index,
            patients_test.to_numpy(),
            y_test.to_numpy(),
            predictions,
            positive_probabilities,
            positive_scores,
        ):
            prediction_records.append({
                "fold": fold_number,
                "repeat": repeat_number,
                "sample_id": sample_id,
                "patient_id": patient_id,
                "y_true": int(actual),
                "y_pred": int(predicted),
                "probability_positive": float(probability),
                "positive_score": float(score),
                "score_type": score_type,

                # Threshold provenance is retained per prediction.
                "decision_threshold": decision_threshold,
                "target_sensitivity": float(target_sensitivity),
                "target_sensitivity_met": bool(
                    threshold_result["target_sensitivity_met"]
                ),
            })

    fold_metrics = pd.DataFrame(fold_records)
    predictions_frame = pd.DataFrame(prediction_records)
    best_parameters = pd.DataFrame(parameter_records)

    if fold_metrics.empty:
        raise RuntimeError(
            "Nested CV completed without any outer-fold results."
        )

    n_folds = len(fold_metrics)

    feature_frequency = pd.DataFrame(
        [
            {
                "feature": feature,
                "selected_folds": count,
                "selection_frequency": count / n_folds,
            }
            for feature, count in selected_feature_counts.items()
        ],
        columns=[
            "feature",
            "selected_folds",
            "selection_frequency",
        ],
    )

    if not feature_frequency.empty:
        feature_frequency = (
            feature_frequency
            .sort_values(
                ["selected_folds", "feature"],
                ascending=[False, True],
            )
            .reset_index(drop=True)
        )

    summary = _summarize_metrics(fold_metrics)

    return NestedCVResult(
        fold_metrics=fold_metrics,
        predictions=predictions_frame,
        feature_frequency=feature_frequency,
        best_parameters=best_parameters,
        summary=summary,
    )
