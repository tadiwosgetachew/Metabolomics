
"""Bootstrap confidence intervals for cross-validated PLS-DA predictions."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_bootstrap_settings(n_bootstrap, confidence_level):
    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer.")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")


def _summarize_bootstrap(metric_values, estimate, confidence_level):
    """Return a point estimate and percentile confidence interval."""
    values = np.asarray(metric_values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        lower = np.nan
        upper = np.nan
    else:
        alpha = 1 - confidence_level
        lower, upper = np.percentile(
            values,
            [100 * alpha / 2, 100 * (1 - alpha / 2)],
        )

    return {
        "estimate": float(estimate),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
    }


def _stratified_bootstrap_indices(y, rng):
    """Sample observations with replacement within each class."""
    y = np.asarray(y)
    sampled = []

    for label in np.unique(y):
        class_indices = np.flatnonzero(y == label)
        sampled.append(
            rng.choice(class_indices, size=len(class_indices), replace=True)
        )

    return np.concatenate(sampled)


def bootstrap_binary_metrics(
    y_true,
    y_score,
    positive_label,
    n_bootstrap=2000,
    confidence_level=0.95,
    threshold=0.0,
    random_state=42,
):
    """
    Estimate binary classification metrics and stratified bootstrap CIs.

    Parameters
    ----------
    y_true : array-like
        True binary class labels.
    y_score : array-like
        Continuous scores oriented toward positive_label.
    positive_label : str or int
        Label represented by positive scores.
    n_bootstrap : int
        Number of bootstrap replicates.
    confidence_level : float
        Confidence level, e.g. 0.95.
    threshold : float
        Classification threshold applied to y_score.
    random_state : int
        Random seed.

    Returns
    -------
    pandas.DataFrame
        Columns: metric, estimate, ci_lower, ci_upper.
    """
    _validate_bootstrap_settings(n_bootstrap, confidence_level)

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("y_true and y_score must be one-dimensional.")

    if len(y_true) != len(y_score) or len(y_true) == 0:
        raise ValueError("y_true and y_score must have equal nonzero lengths.")

    if pd.isna(y_true).any():
        raise ValueError("y_true contains missing labels.")

    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains non-finite values.")

    classes = np.unique(y_true)

    if len(classes) != 2:
        raise ValueError("Binary bootstrap requires exactly two classes.")

    if positive_label not in classes:
        raise ValueError("positive_label is not present in y_true.")

    y_binary = (y_true == positive_label).astype(int)
    y_pred = (y_score >= threshold).astype(int)

    def calculate_metrics(indices):
        truth = y_binary[indices]
        scores = y_score[indices]
        predicted = (scores >= threshold).astype(int)

        return {
            "accuracy": accuracy_score(truth, predicted),
            "balanced_accuracy": balanced_accuracy_score(truth, predicted),
            "sensitivity": recall_score(
                truth, predicted, zero_division=0
            ),
            "specificity": recall_score(
                1 - truth, 1 - predicted, zero_division=0
            ),
            "precision": precision_score(
                truth, predicted, zero_division=0
            ),
            "f1": f1_score(truth, predicted, zero_division=0),
            "roc_auc": roc_auc_score(truth, scores),
        }

    all_indices = np.arange(len(y_true))
    point_estimates = calculate_metrics(all_indices)

    rng = np.random.default_rng(random_state)
    bootstrap_values = {name: [] for name in point_estimates}

    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(y_true, rng)
        metrics = calculate_metrics(indices)

        for name, value in metrics.items():
            bootstrap_values[name].append(value)

    rows = []

    for name, estimate in point_estimates.items():
        result = _summarize_bootstrap(
            bootstrap_values[name],
            estimate,
            confidence_level,
        )
        rows.append({"metric": name, **result})

    return pd.DataFrame(rows)


def bootstrap_multiclass_metrics(
    y_true,
    y_scores,
    n_bootstrap=2000,
    confidence_level=0.95,
    random_state=42,
):
    """
    Estimate multiclass metrics and stratified bootstrap CIs.

    Parameters
    ----------
    y_true : array-like
        True class labels.
    y_scores : pandas.DataFrame
        Predicted response scores. Columns must be class labels and
        rows must correspond to y_true in the same order.
    n_bootstrap : int
        Number of bootstrap replicates.
    confidence_level : float
        Confidence level, e.g. 0.95.
    random_state : int
        Random seed.

    Returns
    -------
    pandas.DataFrame
        Point estimates and percentile confidence intervals.
    """
    _validate_bootstrap_settings(n_bootstrap, confidence_level)

    y_true = np.asarray(y_true)

    if not isinstance(y_scores, pd.DataFrame):
        raise TypeError("y_scores must be a pandas DataFrame.")

    scores = y_scores.to_numpy(dtype=float)
    classes = list(y_scores.columns)

    if y_true.ndim != 1 or len(y_true) != len(scores):
        raise ValueError("y_true and y_scores must have matching rows.")

    if len(y_true) == 0 or len(classes) < 3:
        raise ValueError("Multiclass bootstrap requires at least three classes.")

    if pd.isna(y_true).any():
        raise ValueError("y_true contains missing labels.")

    if not np.isfinite(scores).all():
        raise ValueError("y_scores contains non-finite values.")

    if set(np.unique(y_true)) != set(classes):
        raise ValueError("y_true labels must match y_scores columns.")

    class_indices = {label: i for i, label in enumerate(classes)}

    def calculate_metrics(indices):
        truth = y_true[indices]
        sampled_scores = scores[indices]

        predicted_indices = np.argmax(sampled_scores, axis=1)
        predicted = np.asarray(classes, dtype=object)[predicted_indices]

        metrics = {
            "accuracy": accuracy_score(truth, predicted),
            "balanced_accuracy": balanced_accuracy_score(truth, predicted),
            "macro_precision": precision_score(
                truth, predicted, labels=classes,
                average="macro", zero_division=0,
            ),
            "macro_recall": recall_score(
                truth, predicted, labels=classes,
                average="macro", zero_division=0,
            ),
            "macro_f1": f1_score(
                truth, predicted, labels=classes,
                average="macro", zero_division=0,
            ),
            "weighted_f1": f1_score(
                truth, predicted, labels=classes,
                average="weighted", zero_division=0,
            ),
        }

        one_vs_rest_auc = []
        class_support = []

        for label in classes:
            binary_truth = (truth == label).astype(int)
            score_column = sampled_scores[:, class_indices[label]]

            auc = roc_auc_score(binary_truth, score_column)
            one_vs_rest_auc.append(auc)
            class_support.append(np.sum(binary_truth))

            metrics[f"roc_auc_{label}"] = auc
            metrics[f"sensitivity_{label}"] = recall_score(
                binary_truth,
                (predicted == label).astype(int),
                zero_division=0,
            )

            specificity = recall_score(
                1 - binary_truth,
                (predicted != label).astype(int),
                zero_division=0,
            )
            metrics[f"specificity_{label}"] = specificity

        metrics["macro_roc_auc"] = float(np.mean(one_vs_rest_auc))
        metrics["weighted_roc_auc"] = float(
            np.average(one_vs_rest_auc, weights=class_support)
        )

        return metrics

    all_indices = np.arange(len(y_true))
    point_estimates = calculate_metrics(all_indices)

    rng = np.random.default_rng(random_state)
    bootstrap_values = {name: [] for name in point_estimates}

    for _ in range(n_bootstrap):
        indices = _stratified_bootstrap_indices(y_true, rng)
        metrics = calculate_metrics(indices)

        for name, value in metrics.items():
            bootstrap_values[name].append(value)

    rows = []

    for name, estimate in point_estimates.items():
        result = _summarize_bootstrap(
            bootstrap_values[name],
            estimate,
            confidence_level,
        )
        rows.append({"metric": name, **result})

    return pd.DataFrame(rows)
