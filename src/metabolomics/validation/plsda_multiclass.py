"""Patient-aware repeated cross-validation for multiclass PLS-DA."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler

from metabolomics.exploratory.plsda import calculate_vip
from metabolomics.validation.splitting import (
    make_repeated_splits, validate_patient_ids,
)


@dataclass
class MulticlassPLSDAValidationResult:
    """Results from repeated cross-validation of multiclass PLS-DA."""
    classes: list
    fold_metrics: pd.DataFrame
    summary_metrics: pd.DataFrame
    predictions: pd.DataFrame
    confusion_matrix: pd.DataFrame
    roc_curves: dict
    vip_stability: pd.DataFrame


def _validate_inputs(X, groups, n_splits, n_repeats, n_components):
    """Validate multiclass data and cross-validation settings."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series.")
    if X.empty or X.shape[1] == 0:
        raise ValueError("X must contain samples and features.")
    if not X.index.is_unique or not groups.index.is_unique:
        raise ValueError("X and groups must have unique indexes.")
    if not X.index.equals(groups.index):
        raise ValueError("X and groups indexes must match exactly.")
    if groups.isna().any():
        raise ValueError("groups contains missing labels.")
    for name, value, minimum in (
        ("n_splits", n_splits, 2),
        ("n_repeats", n_repeats, 1),
        ("n_components", n_components, 1),
    ):
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    try:
        values = X.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain only numeric features.") from exc
    if np.isinf(values).any():
        raise ValueError("X contains infinite values.")
    if np.isnan(values).all(axis=0).any():
        raise ValueError("X contains a feature with all values missing.")
    classes = sorted(pd.unique(groups).tolist(), key=str)
    if len(classes) < 3:
        raise ValueError("Multiclass validation requires at least 3 classes.")
    if groups.value_counts().min() < n_splits:
        raise ValueError("Every class must contain at least n_splits samples.")
    return values, classes


def _fit_multiclass_fold(
    X_train, y_train, X_test, classes, feature_names, n_components
):
    """Fit preprocessing and multiclass PLS-DA on a training fold."""
    imputer = SimpleImputer(strategy="mean")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    if X_train_imputed.shape[1] != len(feature_names):
        raise ValueError(
            "A feature was removed during imputation; inspect all-missing "
            "features in the training fold."
        )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_imputed), columns=feature_names
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_imputed), columns=feature_names
    )
    Y_train = pd.get_dummies(pd.Series(y_train)).reindex(
        columns=classes, fill_value=0
    ).astype(float)
    max_components = min(
        n_components, X_train_scaled.shape[1], X_train_scaled.shape[0] - 1
    )
    if max_components < 1:
        raise ValueError("Insufficient training samples for PLS-DA.")
    model = PLSRegression(n_components=max_components, scale=False)
    model.fit(X_train_scaled, Y_train)
    predicted_responses = np.asarray(model.predict(X_test_scaled), dtype=float)
    if predicted_responses.ndim == 1:
        predicted_responses = predicted_responses.reshape(-1, 1)
    return predicted_responses, calculate_vip(model)


def _calculate_fold_metrics(y_true, predicted, scores, classes):
    """Calculate multiclass metrics for one held-out fold."""
    metrics = {
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "macro_precision": precision_score(
            y_true, predicted, labels=classes, average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            y_true, predicted, labels=classes, average="macro",
            zero_division=0,
        ),
        "macro_f1": f1_score(
            y_true, predicted, labels=classes, average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_true, predicted, labels=classes, average="weighted",
            zero_division=0,
        ),
        # PLS regression responses are not guaranteed to be normalized
        # probabilities. Calculate one-vs-rest AUC separately for each
        # class, which accepts continuous response scores directly.
        "macro_roc_auc_ovr": float(np.mean([
            roc_auc_score(
                np.asarray(y_true) == class_label,
                np.asarray(scores)[:, class_index],
            )
            for class_index, class_label in enumerate(classes)
        ])),
        "weighted_roc_auc_ovr": float(np.average(
            [
                roc_auc_score(
                    np.asarray(y_true) == class_label,
                    np.asarray(scores)[:, class_index],
                )
                for class_index, class_label in enumerate(classes)
            ],
            weights=[
                np.sum(np.asarray(y_true) == class_label)
                for class_label in classes
            ],
        )),
    }
    return metrics


def validate_plsda_multiclass(
    X, groups, n_components=2, n_splits=5, n_repeats=10,
    random_state=42, patient_ids=None,
):
    """Validate multiclass PLS-DA with patient-aware repeated CV."""
    values, classes = _validate_inputs(
        X, groups, n_splits, n_repeats, n_components
    )
    patient_ids = validate_patient_ids(X, patient_ids)
    y = groups.to_numpy()
    splits = make_repeated_splits(
        X, y, n_splits, n_repeats, random_state, patient_ids
    )
    n_samples = len(y)
    score_sums = np.zeros((n_samples, len(classes)), dtype=float)
    prediction_counts = np.zeros(n_samples, dtype=int)
    fold_metric_rows = []
    vip_rows = []

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        fold_scores, fold_vip = _fit_multiclass_fold(
            values[train_idx], y[train_idx], values[test_idx],
            classes, X.columns.tolist(), n_components,
        )
        fold_predictions = np.asarray(classes, dtype=object)[
            np.argmax(fold_scores, axis=1)
        ]
        metrics = _calculate_fold_metrics(
            y[test_idx], fold_predictions, fold_scores, classes
        )
        metrics["repeat"] = (fold_number - 1) // n_splits + 1
        metrics["fold"] = (fold_number - 1) % n_splits + 1
        fold_metric_rows.append(metrics)
        score_sums[test_idx] += fold_scores
        prediction_counts[test_idx] += 1
        vip_rows.append(fold_vip.rename(fold_number))

    if not np.all(prediction_counts == n_repeats):
        raise RuntimeError(
            "Some samples did not receive exactly one prediction per repeat."
        )
    aggregated_scores = score_sums / prediction_counts[:, None]
    predicted_classes = np.asarray(classes, dtype=object)[
        np.argmax(aggregated_scores, axis=1)
    ]
    predictions = pd.DataFrame(
        {"true_class": y, "predicted_class": predicted_classes},
        index=X.index,
    )
    for class_index, class_label in enumerate(classes):
        predictions[f"response_{class_label}"] = aggregated_scores[:, class_index]
    predictions["prediction_count"] = prediction_counts

    fold_metrics = pd.DataFrame(fold_metric_rows)
    metric_columns = [
        col for col in fold_metrics.columns if col not in {"repeat", "fold"}
    ]
    summary_metrics = pd.DataFrame({
        "mean": fold_metrics[metric_columns].mean(),
        "sd": fold_metrics[metric_columns].std(ddof=1),
    })
    summary_metrics.index.name = "metric"

    cm = confusion_matrix(y, predicted_classes, labels=classes)
    confusion = pd.DataFrame(
        cm, index=pd.Index(classes, name="true_class"),
        columns=pd.Index(classes, name="predicted_class"),
    )
    roc_curves = {}
    for class_index, class_label in enumerate(classes):
        binary_truth = (y == class_label).astype(int)
        fpr, tpr, thresholds = roc_curve(
            binary_truth, aggregated_scores[:, class_index]
        )
        roc_curves[class_label] = pd.DataFrame({
            "false_positive_rate": fpr,
            "true_positive_rate": tpr,
            "threshold": thresholds,
        })

    vip_frame = pd.DataFrame(vip_rows)
    vip_frame.index.name = "fold"
    vip_stability = pd.DataFrame({
        "mean_vip": vip_frame.mean(axis=0),
        "sd_vip": vip_frame.std(axis=0),
        "proportion_vip_above_1": (vip_frame > 1).mean(axis=0),
    })
    vip_stability.index.name = "metabolite"
    vip_stability = vip_stability.sort_values("mean_vip", ascending=False)

    return MulticlassPLSDAValidationResult(
        classes=classes,
        fold_metrics=fold_metrics,
        summary_metrics=summary_metrics,
        predictions=predictions,
        confusion_matrix=confusion,
        roc_curves=roc_curves,
        vip_stability=vip_stability,
    )
