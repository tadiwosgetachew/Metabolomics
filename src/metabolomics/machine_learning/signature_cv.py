
"""Patient-aware cross-validation for biological-signature classifiers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from ..validation.splitting import make_repeated_splits
from .datasets import ComparisonDataset
from .signatures import (
    BiologicalSignatureResult,
    EmptyBiologicalSignatureError,
    select_biological_signature,
)


EmptySignaturePolicy = Literal["record", "raise"]


@dataclass
class SignatureCVResult:
    """Results from patient-aware biological-signature CV."""

    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    feature_frequency: pd.DataFrame
    fold_signatures: pd.DataFrame
    summary: pd.DataFrame

    @property
    def n_outer_folds(self) -> int:
        """Return the total number of attempted outer folds."""
        return len(self.fold_metrics)

    @property
    def n_valid_folds(self) -> int:
        """Return the number of folds with fitted classifiers."""
        if self.fold_metrics.empty:
            return 0

        return int(
            (self.fold_metrics["status"] == "completed").sum()
        )

    @property
    def n_empty_signature_folds(self) -> int:
        """Return the number of folds with empty signatures."""
        if self.fold_metrics.empty:
            return 0

        return int(
            (self.fold_metrics["status"] == "empty_signature").sum()
        )

    @property
    def validation_coverage(self) -> float:
        """Fraction of attempted folds with valid classifier results."""
        if self.n_outer_folds == 0:
            return 0.0

        return self.n_valid_folds / self.n_outer_folds


def _calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate binary metrics with class 1 as positive."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }


def _make_patient_aware_splits(
    X: pd.DataFrame,
    y: pd.Series,
    patient_ids: pd.Series,
    n_splits: int,
    n_repeats: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create CV splits and verify patient independence."""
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
        raise ValueError("The splitting function returned no CV splits.")

    for train_indices, test_indices in splits:
        train_indices = np.asarray(train_indices, dtype=int)
        test_indices = np.asarray(test_indices, dtype=int)

        if len(train_indices) == 0 or len(test_indices) == 0:
            raise ValueError("A CV split contains an empty partition.")

        train_patients = set(
            patient_ids.iloc[train_indices].astype(str)
        )
        test_patients = set(
            patient_ids.iloc[test_indices].astype(str)
        )

        if train_patients.intersection(test_patients):
            raise RuntimeError(
                "Patient leakage detected: a patient occurs in both "
                "training and test partitions."
            )

    return splits


def _summarize_metrics(
    fold_metrics: pd.DataFrame,
    total_folds: int,
) -> pd.DataFrame:
    """Summarize valid fold metrics and report validation coverage."""
    metric_columns = [
        "roc_auc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
    ]

    records = []

    for metric in metric_columns:
        values = (
            fold_metrics[metric].dropna()
            if metric in fold_metrics.columns
            else pd.Series(dtype=float)
        )

        valid_folds = len(values)

        records.append(
            {
                "metric": metric,
                "mean": values.mean() if valid_folds else np.nan,
                "std": values.std(ddof=1) if valid_folds > 1 else np.nan,
                "n_folds": valid_folds,
                "total_folds": total_folds,
                "coverage": (
                    valid_folds / total_folds
                    if total_folds
                    else 0.0
                ),
            }
        )

    return pd.DataFrame(records)


def run_signature_cross_validation(
    dataset: ComparisonDataset,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = 42,
    vip_threshold: float = 1.0,
    alpha: float = 0.05,
    test: str = "welch",
    n_components: int = 1,
    rf_n_estimators: int = 300,
    empty_signature_policy: EmptySignaturePolicy = "record",
) -> SignatureCVResult:
    """Evaluate training-fold biological signatures with patient-aware CV.

    Each fold independently:
    1. Selects metabolites using PLS-DA VIP and BH-FDR on training data.
    2. Fits a median-imputation and Random Forest pipeline using only
       the selected training metabolites.
    3. Evaluates predictions on the untouched test partition.

    Empty signatures are never replaced with all metabolites.

    Parameters
    ----------
    dataset:
        Prepared binary comparison dataset.
    n_splits:
        Number of folds in each repeat.
    n_repeats:
        Number of repeated CV runs.
    random_state:
        Random seed for splitting and classifier fitting.
    vip_threshold:
        Strict VIP selection threshold.
    alpha:
        Strict BH-adjusted p-value threshold.
    test:
        Differential test used for signature selection.
    n_components:
        Number of PLS-DA components.
    rf_n_estimators:
        Number of trees in each Random Forest.
    empty_signature_policy:
        "record" records empty folds and continues without fitting a
        classifier for those folds. "raise" stops at the first empty fold.

    Notes
    -----
    Performance summaries use only valid folds. Their coverage is reported
    relative to all attempted folds.

    Feature-selection frequencies use all attempted folds as the
    denominator, including folds with empty signatures.
    """
    if not isinstance(dataset, ComparisonDataset):
        raise TypeError("dataset must be a ComparisonDataset.")

    for name, value in {
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "rf_n_estimators": rf_n_estimators,
        "n_components": n_components,
    }.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer.")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1.")

    if rf_n_estimators < 1:
        raise ValueError("rf_n_estimators must be positive.")

    if n_components < 1:
        raise ValueError("n_components must be positive.")

    if not isinstance(random_state, int) or isinstance(random_state, bool):
        raise TypeError("random_state must be an integer.")

    if random_state < 0:
        raise ValueError("random_state must be non-negative.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")

    if vip_threshold < 0:
        raise ValueError("vip_threshold must be non-negative.")

    if empty_signature_policy not in ("record", "raise"):
        raise ValueError(
            "empty_signature_policy must be 'record' or 'raise'."
        )

    X = dataset.X.copy()
    y = dataset.y.copy()
    patient_ids = dataset.patient_ids.copy()

    if not X.index.equals(y.index):
        raise ValueError("X and y indexes must match exactly.")

    if not X.index.equals(patient_ids.index):
        raise ValueError("X and patient_ids indexes must match exactly.")

    if set(pd.unique(y)) != {0, 1}:
        raise ValueError("Signature CV requires labels encoded as 0 and 1.")

    splits = _make_patient_aware_splits(
        X=X,
        y=y,
        patient_ids=patient_ids,
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    fold_records = []
    prediction_records = []
    signature_records = []
    selected_feature_counts: Counter = Counter()

    for fold_number, (train_indices, test_indices) in enumerate(
        splits,
        start=1,
    ):
        X_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]
        patients_train = patient_ids.iloc[train_indices]
        patients_test = patient_ids.iloc[test_indices]

        repeat_number = (fold_number - 1) // n_splits + 1
        fold_in_repeat = (fold_number - 1) % n_splits + 1

        groups_train = pd.Series(
            np.where(
                y_train.to_numpy() == 1,
                dataset.positive_group,
                dataset.negative_group,
            ),
            index=X_train.index,
            name="Groups",
        )

        try:
            signature_result: BiologicalSignatureResult = (
                select_biological_signature(
                    X_train=X_train,
                    groups_train=groups_train,
                    group1=dataset.positive_group,
                    group2=dataset.negative_group,
                    vip_threshold=vip_threshold,
                    alpha=alpha,
                    test=test,
                    n_components=n_components,
                    empty_policy="allow",
                )
            )
        except EmptyBiologicalSignatureError as exc:
            if empty_signature_policy == "raise":
                raise EmptyBiologicalSignatureError(
                    f"Outer fold {fold_number} produced an empty biological "
                    "signature. No classifier was fitted for this fold."
                ) from exc

            signature_result = None

        selected_features = (
            signature_result.selected_features
            if signature_result is not None
            else []
        )

        if not selected_features:
            if empty_signature_policy == "raise":
                raise EmptyBiologicalSignatureError(
                    f"Outer fold {fold_number} produced an empty biological "
                    "signature. No classifier was fitted for this fold."
                )

            fold_records.append(
                {
                    "fold": fold_number,
                    "repeat": repeat_number,
                    "fold_in_repeat": fold_in_repeat,
                    "n_train_samples": len(train_indices),
                    "n_test_samples": len(test_indices),
                    "n_train_patients": patients_train.nunique(),
                    "n_test_patients": patients_test.nunique(),
                    "n_selected_features": 0,
                    "status": "empty_signature",
                    "roc_auc": np.nan,
                    "balanced_accuracy": np.nan,
                    "sensitivity": np.nan,
                    "specificity": np.nan,
                }
            )
            continue

        classifier = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=rf_n_estimators,
                        random_state=random_state + fold_number,
                        class_weight="balanced",
                        n_jobs=1,
                    ),
                ),
            ]
        )

        classifier.fit(
            X_train.loc[:, selected_features],
            y_train,
        )

        predictions = classifier.predict(
            X_test.loc[:, selected_features]
        )

        probability_matrix = classifier.predict_proba(
            X_test.loc[:, selected_features]
        )

        positive_indices = np.flatnonzero(
            classifier.classes_ == 1
        )

        if len(positive_indices) != 1:
            raise RuntimeError(
                "The fitted classifier does not expose class 1 "
                "as exactly one probability column."
            )

        positive_probabilities = probability_matrix[:, positive_indices[0]]

        metrics = _calculate_metrics(
            y_true=y_test.to_numpy(),
            y_pred=predictions,
            probabilities=positive_probabilities,
        )

        fold_records.append(
            {
                "fold": fold_number,
                "repeat": repeat_number,
                "fold_in_repeat": fold_in_repeat,
                "n_train_samples": len(train_indices),
                "n_test_samples": len(test_indices),
                "n_train_patients": patients_train.nunique(),
                "n_test_patients": patients_test.nunique(),
                "n_selected_features": len(selected_features),
                "status": "completed",
                **metrics,
            }
        )

        selected_feature_counts.update(selected_features)

        for row in signature_result.signature.to_dict("records"):
            signature_records.append(
                {
                    "fold": fold_number,
                    "repeat": repeat_number,
                    **row,
                }
            )

        for sample_id, patient_id, actual, predicted, probability in zip(
            X_test.index,
            patients_test.to_numpy(),
            y_test.to_numpy(),
            predictions,
            positive_probabilities,
        ):
            prediction_records.append(
                {
                    "fold": fold_number,
                    "repeat": repeat_number,
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "y_true": int(actual),
                    "y_pred": int(predicted),
                    "probability_positive": float(probability),
                }
            )

    fold_metrics = pd.DataFrame(fold_records)

    predictions_frame = pd.DataFrame(
        prediction_records,
        columns=[
            "fold",
            "repeat",
            "sample_id",
            "patient_id",
            "y_true",
            "y_pred",
            "probability_positive",
        ],
    )

    fold_signatures = pd.DataFrame(signature_records)

    if fold_signatures.empty:
        fold_signatures = pd.DataFrame(
            columns=[
                "fold",
                "repeat",
                "metabolite",
                "vip",
                "pvalue_adj",
            ]
        )

    total_folds = len(fold_metrics)

    feature_frequency = pd.DataFrame(
        [
            {
                "feature": feature,
                "selected_folds": count,
                "selection_frequency": count / total_folds,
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

    summary = _summarize_metrics(
        fold_metrics=fold_metrics,
        total_folds=total_folds,
    )

    return SignatureCVResult(
        fold_metrics=fold_metrics,
        predictions=predictions_frame,
        feature_frequency=feature_frequency,
        fold_signatures=fold_signatures,
        summary=summary,
    )
