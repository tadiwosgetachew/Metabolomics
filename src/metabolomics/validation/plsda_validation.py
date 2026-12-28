"""Leakage-safe, patient-aware cross-validation of binary PLS-DA models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_curve, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from metabolomics.exploratory.plsda import calculate_vip
from metabolomics.validation.splitting import (
    make_repeated_splits,
    permute_labels_by_patient,
    validate_patient_ids,
)


@dataclass
class PLSDAValidationResult:
    """Results from binary PLS-DA cross-validation."""
    comparison: str
    positive_class: str
    negative_class: str
    fold_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    predictions: pd.DataFrame
    roc_curve: pd.DataFrame
    confusion_matrix: pd.DataFrame
    permutation_results: pd.DataFrame
    permutation_pvalue: float
    vip_stability: pd.DataFrame


def _validate_inputs(X, groups, n_splits, n_repeats, n_components):
    """Validate binary PLS-DA validation inputs."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")
    if X.empty or X.shape[1] == 0:
        raise ValueError("X must contain samples and features.")
    if not X.index.is_unique or not groups.index.is_unique:
        raise ValueError("Sample indices must be unique.")
    if not X.index.equals(groups.index):
        raise ValueError("X and groups must have identical indices.")
    if groups.isna().any():
        raise ValueError("Group labels cannot be missing.")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("All features must be numeric.")
    values = X.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("X contains infinite values.")
    if np.isnan(values).all(axis=0).any():
        raise ValueError("X contains an entirely missing feature.")
    if groups.nunique() != 2:
        raise ValueError("Binary PLS-DA requires exactly two groups.")
    for name, value, minimum in (
        ("n_splits", n_splits, 2),
        ("n_repeats", n_repeats, 1),
        ("n_components", n_components, 1),
    ):
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    counts = groups.value_counts()
    if counts.min() < n_splits:
        raise ValueError("Each group must contain at least n_splits samples.")
    return sorted(groups.unique().tolist(), key=str)


def _fit_fold(X_train, y_train, X_test, classes, n_components):
    """Fit imputation, scaling and PLS-DA on training data only."""
    imputer = SimpleImputer(strategy="mean")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    feature_names = X_train.columns.tolist()
    if X_train_imputed.shape[1] != len(feature_names):
        raise ValueError(
            "A feature was removed during imputation; inspect training-fold "
            "missingness and constant/all-missing features."
        )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_imputed),
        index=X_train.index,
        columns=feature_names,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_imputed),
        index=X_test.index,
        columns=feature_names,
    )
    Y_train = pd.get_dummies(y_train).reindex(
        columns=classes, fill_value=0
    ).astype(float)

    max_components = min(
        n_components, X_train_scaled.shape[1], X_train_scaled.shape[0] - 1
    )
    if max_components < 1:
        raise ValueError("Insufficient training samples or features.")

    model = PLSRegression(n_components=max_components, scale=False)
    model.fit(X_train_scaled, Y_train)
    predicted_response = np.asarray(model.predict(X_test_scaled), dtype=float)
    scores = predicted_response[:, 1] - predicted_response[:, 0]
    return scores, calculate_vip(model)


def _calculate_fold_metrics(y_true, scores, positive_class):
    """Calculate binary metrics using zero as the response-difference threshold."""
    y_binary = (np.asarray(y_true) == positive_class).astype(int)
    predicted = (np.asarray(scores) >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_binary, predicted, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": accuracy_score(y_binary, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_binary, predicted),
        "sensitivity": recall_score(y_binary, predicted, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision": precision_score(y_binary, predicted, zero_division=0),
        "f1": f1_score(y_binary, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_binary, scores),
    }


def _make_cv_splits(
    X, groups, n_splits, n_repeats, random_state, patient_ids=None
):
    """Compatibility wrapper around the shared patient-aware splitter."""
    return make_repeated_splits(
        X, groups.to_numpy(), n_splits, n_repeats, random_state, patient_ids
    )


def _cross_validate(
    X, groups, classes, n_components, n_splits, n_repeats,
    random_state, collect_vip=True, patient_ids=None,
):
    """Run repeated patient-aware CV and return fold-level results."""
    splits = _make_cv_splits(
        X, groups, n_splits, n_repeats, random_state, patient_ids
    )
    negative_class, positive_class = classes
    records = []
    prediction_records = []
    vip_records = []

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = groups.iloc[train_idx], groups.iloc[test_idx]
        scores, vip = _fit_fold(
            X_train, y_train, X_test, classes, n_components
        )
        repeat_number = (fold_number - 1) // n_splits + 1
        fold_in_repeat = (fold_number - 1) % n_splits + 1
        metrics = _calculate_fold_metrics(
            y_test.to_numpy(), scores, positive_class
        )
        records.append({
            "repeat": repeat_number,
            "fold": fold_in_repeat,
            "n_test": len(test_idx),
            **metrics,
        })
        for sample_id, true_label, score in zip(X_test.index, y_test, scores):
            prediction_records.append({
                "sample_id": sample_id,
                "true_label": true_label,
                "score": float(score),
                "repeat": repeat_number,
                "fold": fold_in_repeat,
            })
        if collect_vip:
            vip_records.append(vip.rename(f"fold_{fold_number}"))

    return (
        pd.DataFrame(records),
        pd.DataFrame(prediction_records),
        vip_records,
    )


def validate_plsda(
    X, groups, n_components=2, n_splits=5, n_repeats=10,
    n_permutations=0, random_state=42, patient_ids=None,
):
    """Validate binary PLS-DA with patient-aware repeated CV.

    The second class in sorted class order is treated as the positive class.
    The optional internal permutation loop is retained for compatibility;
    for production permutation tests, use the resumable permutation module.
    """
    classes = _validate_inputs(
        X, groups, n_splits, n_repeats, n_components
    )
    if not isinstance(n_permutations, int) or n_permutations < 0:
        raise ValueError("n_permutations must be a non-negative integer.")
    patient_ids = validate_patient_ids(X, patient_ids)
    negative_class, positive_class = classes
    comparison = f"{negative_class}_vs_{positive_class}"

    fold_metrics, fold_predictions, vip_records = _cross_validate(
        X, groups, classes, n_components, n_splits, n_repeats,
        random_state, collect_vip=True, patient_ids=patient_ids,
    )
    summary_metrics = (
        fold_metrics.drop(columns=["repeat", "fold", "n_test"])
        .agg(["mean", "std"]).T.reset_index()
        .rename(columns={"index": "metric"})
    )
    predictions = (
        fold_predictions.groupby("sample_id")
        .agg(true_label=("true_label", "first"), score=("score", "mean"))
        .reset_index()
    )
    predictions["predicted_label"] = np.where(
        predictions["score"] >= 0, positive_class, negative_class
    )
    y_binary = (predictions["true_label"] == positive_class).astype(int)
    fpr, tpr, thresholds = roc_curve(y_binary, predictions["score"])
    roc_data = pd.DataFrame({
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "threshold": thresholds,
    })
    matrix = confusion_matrix(
        predictions["true_label"], predictions["predicted_label"],
        labels=classes,
    )
    confusion = pd.DataFrame(
        matrix, index=pd.Index(classes, name="actual"),
        columns=pd.Index(classes, name="predicted"),
    )

    vip_frame = pd.concat(vip_records, axis=1)
    vip_stability = pd.DataFrame({
        "mean_vip": vip_frame.mean(axis=1),
        "std_vip": vip_frame.std(axis=1, ddof=0),
        "vip_gt_1_frequency": (vip_frame > 1).mean(axis=1),
    })
    vip_stability.index.name = "metabolite"
    vip_stability = vip_stability.reset_index().sort_values(
        "mean_vip", ascending=False
    )

    observed_score = float(fold_metrics["balanced_accuracy"].mean())
    permutation_scores = []
    for permutation in range(n_permutations):
        shuffled_groups = permute_labels_by_patient(
            groups, patient_ids, random_state + permutation + 1
        )
        perm_metrics, _, _ = _cross_validate(
            X, shuffled_groups, classes, n_components, n_splits, n_repeats,
            random_state + permutation + 1, collect_vip=False,
            patient_ids=patient_ids,
        )
        permutation_scores.append(
            float(perm_metrics["balanced_accuracy"].mean())
        )

    permutation_pvalue = (
        (1 + np.sum(np.asarray(permutation_scores) >= observed_score))
        / (n_permutations + 1)
        if n_permutations else np.nan
    )
    permutation_results = pd.DataFrame({
        "permutation": np.arange(1, n_permutations + 1),
        "balanced_accuracy": permutation_scores,
    })

    return PLSDAValidationResult(
        comparison=comparison,
        positive_class=positive_class,
        negative_class=negative_class,
        fold_metrics=fold_metrics,
        summary_metrics=summary_metrics,
        predictions=predictions,
        roc_curve=roc_data,
        confusion_matrix=confusion,
        permutation_results=permutation_results,
        permutation_pvalue=float(permutation_pvalue),
        vip_stability=vip_stability,
    )
