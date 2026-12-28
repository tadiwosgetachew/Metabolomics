
"""Reporting for metabolomics machine-learning analyses.

Exports:
- Tabular reports: CSV, Excel, and JSON.
- Static figures: PNG only.
- Dashboard-ready interactive figures: Plotly JSON.
- Selected interactive figures: HTML.

HTML is generated only for ROC curves, precision-recall curves,
feature-selection stability, and the combined ROC-AUC and
average-precision comparisons.

ROC/PR curves are calculated separately within each CV repeat.
Repeated predictions are never pooled across repeats as if they
were independent.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from metabolomics.machine_learning.nested_cv import NestedCVResult
from metabolomics.machine_learning.signature_cv import SignatureCVResult


CVResult = NestedCVResult | SignatureCVResult

_METRIC_COLUMNS = (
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
)

_PREDICTION_COLUMNS = (
    "repeat",
    "sample_id",
    "y_true",
    "y_pred",
)

_PROBABILITY_COLUMN = "probability_positive"

_REQUIRED_RESULT_ATTRIBUTES = (
    "fold_metrics",
    "predictions",
    "feature_frequency",
    "summary",
)


def _plotly():
    """Import Plotly only when interactive exports are requested."""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Interactive reporting requires Plotly. "
            "Install it with: pip install plotly"
        ) from exc

    return go


def _validate_result(result: CVResult) -> None:
    """Validate the structure of a cross-validation result."""
    for attribute in _REQUIRED_RESULT_ATTRIBUTES:
        if not hasattr(result, attribute):
            raise TypeError(
                f"CV result is missing required attribute: {attribute}"
            )

        if not isinstance(getattr(result, attribute), pd.DataFrame):
            raise TypeError(
                f"CV result attribute '{attribute}' must be "
                "a pandas DataFrame."
            )

    if not isinstance(result, (NestedCVResult, SignatureCVResult)):
        raise TypeError(
            "result must be a NestedCVResult or SignatureCVResult."
        )


def _validate_label(label: str) -> str:
    """Validate a filename-safe report label."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError(
            "Report labels must be non-empty strings."
        )

    cleaned = label.strip()

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*",
        cleaned,
    ):
        raise ValueError(
            "Report labels may contain only letters, numbers, "
            "periods, underscores, and hyphens."
        )

    return cleaned


def _validate_prefix(prefix: str) -> str:
    return _validate_label(prefix)


def _json_safe(value: Any) -> Any:
    """Convert common NumPy and pandas values into JSON-safe values."""
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, float):
        return (
            value
            if np.isfinite(value)
            else None
        )

    if value is None or isinstance(value, (str, int, bool)):
        return value

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return str(value)


def _validate_summary(summary: pd.DataFrame) -> None:
    """Validate the performance summary table."""
    required = {
        "metric",
        "mean",
        "std",
        "n_folds",
    }

    missing = required.difference(summary.columns)

    if missing:
        raise ValueError(
            "Performance summary is missing columns: "
            + ", ".join(sorted(missing))
        )

    unknown = (
        set(summary["metric"].dropna())
        - set(_METRIC_COLUMNS)
    )

    if unknown:
        raise ValueError(
            "Performance summary contains unsupported metrics: "
            + ", ".join(sorted(unknown))
        )


def _validate_predictions(
    predictions: pd.DataFrame,
    require_probability: bool = False,
    require_score: bool = False,
) -> None:
    """Validate binary out-of-fold predictions and scoring fields."""
    required = set(_PREDICTION_COLUMNS)

    if require_probability:
        required.add(_PROBABILITY_COLUMN)

    score_column = None

    if require_score:
        score_column = (
            "positive_score"
            if "positive_score" in predictions.columns
            else _PROBABILITY_COLUMN
        )
        required.add(score_column)

    missing = required.difference(predictions.columns)

    if missing:
        raise ValueError(
            "Predictions are missing required columns: "
            + ", ".join(sorted(missing))
        )

    if predictions.empty:
        raise ValueError(
            "Cannot report empty predictions."
        )

    if predictions[list(required)].isna().any().any():
        raise ValueError(
            "Prediction fields required for reporting "
            "cannot contain missing values."
        )

    for column in ("y_true", "y_pred"):
        if not set(predictions[column].unique()).issubset({0, 1}):
            raise ValueError(
                f"{column} must contain only binary labels 0 and 1."
            )

    if predictions.duplicated(
        subset=["repeat", "sample_id"]
    ).any():
        raise ValueError(
            "Each sample must have exactly one out-of-fold "
            "prediction within each repeat."
        )

    if require_probability:
        probabilities = pd.to_numeric(
            predictions[_PROBABILITY_COLUMN],
            errors="coerce",
        )

        if (
            probabilities.isna().any()
            or not np.isfinite(probabilities).all()
            or not probabilities.between(0, 1).all()
        ):
            raise ValueError(
                "probability_positive must contain finite values "
                "between 0 and 1."
            )

    if require_score and score_column is not None:
        scores = pd.to_numeric(
            predictions[score_column],
            errors="coerce",
        )

        if scores.isna().any() or not np.isfinite(scores).all():
            raise ValueError(
                f"{score_column} must contain finite numeric values."
            )


def _build_confusion_matrix_tables(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build count and row-normalized confusion matrix tables."""
    _validate_predictions(predictions)

    count_records = []
    normalized_records = []

    for repeat, subset in predictions.groupby(
        "repeat",
        sort=True,
    ):
        matrix = pd.crosstab(
            subset["y_true"],
            subset["y_pred"],
        ).reindex(
            index=[0, 1],
            columns=[0, 1],
            fill_value=0,
        )

        normalized = matrix.div(
            matrix.sum(axis=1).replace(0, np.nan),
            axis=0,
        )

        for actual in (0, 1):
            for predicted in (0, 1):
                count_records.append(
                    {
                        "repeat": repeat,
                        "actual_class": actual,
                        "predicted_class": predicted,
                        "count": int(
                            matrix.loc[actual, predicted]
                        ),
                    }
                )

                normalized_records.append(
                    {
                        "repeat": repeat,
                        "actual_class": actual,
                        "predicted_class": predicted,
                        "proportion": normalized.loc[
                            actual,
                            predicted,
                        ],
                    }
                )

    return (
        pd.DataFrame(count_records),
        pd.DataFrame(normalized_records),
    )


def _build_curve_data(
    predictions: pd.DataFrame,
) -> tuple[dict, dict]:
    """Return per-repeat ROC and PR curve coordinates.

    Uses positive_score when available. This supports both
    probability scores and SVM decision-function margins.

    Older result types containing only probability_positive
    remain supported.
    """
    _validate_predictions(
        predictions,
        require_score=True,
    )

    score_column = (
        "positive_score"
        if "positive_score" in predictions.columns
        else _PROBABILITY_COLUMN
    )

    roc_data = {}
    pr_data = {}

    for repeat, subset in predictions.groupby(
        "repeat",
        sort=True,
    ):
        y = subset["y_true"].to_numpy(dtype=int)

        scores = pd.to_numeric(
            subset[score_column],
            errors="raise",
        ).to_numpy(dtype=float)

        if len(np.unique(y)) != 2:
            continue

        fpr, tpr, _ = roc_curve(y, scores)

        precision, recall, _ = precision_recall_curve(
            y,
            scores,
        )

        roc_data[repeat] = {
            "x": fpr,
            "y": tpr,
            "auc": auc(fpr, tpr),
        }

        pr_data[repeat] = {
            "x": recall,
            "y": precision,
            "ap": average_precision_score(y, scores),
            "prevalence": float(np.mean(y)),
        }

    return roc_data, pr_data


def _save_static_figure(
    figure,
    output_dir: Path,
    stem: str,
) -> dict[str, Path]:
    """Save a static PNG figure."""
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = output_dir / f"{stem}.png"

    figure.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return {"png": path}


def _save_plotly_figure(
    figure,
    output_dir: Path,
    stem: str,
    *,
    include_html: bool = False,
) -> dict[str, Path]:
    """Save Plotly JSON and optionally a self-contained HTML report.

    Plotly JSON is intended for future dashboard integration.

    HTML exports embed the Plotly JavaScript library so reports
    work without an external CDN or internet connection.
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = output_dir / f"{stem}.plotly.json"

    json_path.write_text(
        figure.to_json(),
        encoding="utf-8",
    )

    paths = {
        "plotly_json": json_path,
    }

    if include_html:
        html_path = output_dir / f"{stem}.html"

        figure.write_html(
            html_path,
            full_html=True,
            include_plotlyjs=True,
            config={
                "responsive": True,
                "displaylogo": False,
            },
        )

        paths["html"] = html_path

    return paths


def _export_roc_and_pr(
    predictions: pd.DataFrame,
    output_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    """Export ROC and precision-recall figures.

    Both figures receive PNG, Plotly JSON, and interactive HTML.
    """
    go = _plotly()

    roc_data, pr_data = _build_curve_data(predictions)

    paths: dict[str, Path] = {}

    # ROC curve: static PNG.
    fig, ax = plt.subplots(figsize=(7, 6))

    for repeat, curve in roc_data.items():
        label = (
            f"Repeat {repeat} "
            f"(AUC={curve['auc']:.3f})"
        )

        ax.plot(
            curve["x"],
            curve["y"],
            label=label,
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Chance",
    )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"{prefix} — ROC curves by CV repeat",
    )

    ax.legend(loc="lower right")

    if not roc_data:
        ax.text(
            0.5,
            0.5,
            "ROC unavailable: each repeat needs both classes",
            ha="center",
        )

    paths.update(
        {
            f"roc_{key}": value
            for key, value in _save_static_figure(
                fig,
                output_dir,
                f"{prefix}_roc",
            ).items()
        }
    )

    # ROC curve: Plotly JSON and selected HTML.
    pfig = go.Figure()

    for repeat, curve in roc_data.items():
        label = (
            f"Repeat {repeat} "
            f"(AUC={curve['auc']:.3f})"
        )

        pfig.add_trace(
            go.Scatter(
                x=curve["x"],
                y=curve["y"],
                mode="lines",
                name=label,
            )
        )

    pfig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"dash": "dash"},
            name="Chance",
        )
    )

    pfig.update_layout(
        title=f"{prefix} — ROC curves by CV repeat",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )

    if not roc_data:
        pfig.add_annotation(
            text="ROC unavailable: each repeat needs both classes",
            x=0.5,
            y=0.5,
            showarrow=False,
        )

    paths.update(
        {
            f"roc_{key}": value
            for key, value in _save_plotly_figure(
                pfig,
                output_dir,
                f"{prefix}_roc",
                include_html=True,
            ).items()
        }
    )

    # Precision-recall curve: static PNG.
    fig, ax = plt.subplots(figsize=(7, 6))

    for repeat, curve in pr_data.items():
        label = (
            f"Repeat {repeat} "
            f"(AP={curve['ap']:.3f})"
        )

        ax.plot(
            curve["x"],
            curve["y"],
            label=label,
        )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
        title=f"{prefix} — precision-recall curves by CV repeat",
    )

    if pr_data:
        ax.legend(loc="best")

    if not pr_data:
        ax.text(
            0.5,
            0.5,
            "PR curve unavailable: each repeat needs both classes",
            ha="center",
        )

    paths.update(
        {
            f"pr_{key}": value
            for key, value in _save_static_figure(
                fig,
                output_dir,
                f"{prefix}_precision_recall",
            ).items()
        }
    )

    # Precision-recall curve: Plotly JSON and selected HTML.
    pfig = go.Figure()

    for repeat, curve in pr_data.items():
        label = (
            f"Repeat {repeat} "
            f"(AP={curve['ap']:.3f})"
        )

        pfig.add_trace(
            go.Scatter(
                x=curve["x"],
                y=curve["y"],
                mode="lines",
                name=label,
            )
        )

    pfig.update_layout(
        title=f"{prefix} — precision-recall curves by CV repeat",
        xaxis_title="Recall",
        yaxis_title="Precision",
    )

    if not pr_data:
        pfig.add_annotation(
            text="PR curve unavailable: each repeat needs both classes",
            x=0.5,
            y=0.5,
            showarrow=False,
        )

    paths.update(
        {
            f"pr_{key}": value
            for key, value in _save_plotly_figure(
                pfig,
                output_dir,
                f"{prefix}_precision_recall",
                include_html=True,
            ).items()
        }
    )

    return paths


def _export_metric_figures(
    fold_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    """Export fold distributions and metric summaries.

    These figures receive PNG and Plotly JSON, but no HTML.
    """
    go = _plotly()

    paths: dict[str, Path] = {}

    available = [
        metric
        for metric in _METRIC_COLUMNS
        if metric in fold_metrics.columns
    ]

    long = (
        fold_metrics
        .melt(
            value_vars=available,
            var_name="metric",
            value_name="score",
        )
        .dropna()
    )

    if not long.empty:
        fig, ax = plt.subplots(
            figsize=(max(9, len(available) * 0.8), 6)
        )

        data = [
            long.loc[
                long["metric"] == metric,
                "score",
            ].to_numpy()
            for metric in available
        ]

        labels = [
            metric.replace("_", " ")
            for metric in available
        ]

        # Matplotlib 3.9+ uses tick_labels instead of labels.
        ax.boxplot(
            data,
            tick_labels=labels,
            showmeans=True,
        )

        ax.tick_params(
            axis="x",
            rotation=40,
        )

        ax.set(
            ylabel="Outer-fold score",
            title=f"{prefix} — fold-level metric distributions",
        )

        fig.tight_layout()

        paths.update(
            {
                f"fold_metrics_{key}": value
                for key, value in _save_static_figure(
                    fig,
                    output_dir,
                    f"{prefix}_fold_metric_distributions",
                ).items()
            }
        )

        pfig = go.Figure()

        for metric in available:
            values = long.loc[
                long["metric"] == metric,
                "score",
            ]

            pfig.add_trace(
                go.Box(
                    y=values,
                    name=metric.replace("_", " "),
                    boxpoints="all",
                )
            )

        pfig.update_layout(
            title=f"{prefix} — fold-level metric distributions",
            yaxis_title="Outer-fold score",
        )

        paths.update(
            {
                f"fold_metrics_{key}": value
                for key, value in _save_plotly_figure(
                    pfig,
                    output_dir,
                    f"{prefix}_fold_metric_distributions",
                ).items()
            }
        )

    # Mean metric summary.
    valid = summary.loc[
        summary["metric"].isin(available)
    ].copy()

    valid = valid.dropna(
        subset=["mean"]
    )

    if not valid.empty:
        labels = (
            valid["metric"]
            .str.replace("_", " ", regex=False)
            .tolist()
        )

        means = valid["mean"].astype(float).to_numpy()

        stds = (
            pd.to_numeric(
                valid["std"],
                errors="coerce",
            )
            .fillna(0)
            .to_numpy()
        )

        fig, ax = plt.subplots(
            figsize=(max(9, len(labels) * 0.8), 6)
        )

        ax.bar(
            labels,
            means,
            yerr=stds,
            capsize=3,
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Mean outer-fold score")

        ax.set_title(
            f"{prefix} — mean performance (error bars: fold SD)"
        )

        ax.tick_params(
            axis="x",
            rotation=40,
        )

        fig.tight_layout()

        paths.update(
            {
                f"metric_summary_{key}": value
                for key, value in _save_static_figure(
                    fig,
                    output_dir,
                    f"{prefix}_metric_summary",
                ).items()
            }
        )

        pfig = go.Figure()

        pfig.add_trace(
            go.Bar(
                x=labels,
                y=means,
                error_y={
                    "type": "data",
                    "array": stds,
                },
            )
        )

        pfig.update_layout(
            title=f"{prefix} — mean performance (error bars: fold SD)",
            yaxis_title="Mean outer-fold score",
            yaxis={"range": [0, 1.05]},
        )

        paths.update(
            {
                f"metric_summary_{key}": value
                for key, value in _save_plotly_figure(
                    pfig,
                    output_dir,
                    f"{prefix}_metric_summary",
                ).items()
            }
        )

    return paths


def _export_feature_frequency(
    feature_frequency: pd.DataFrame,
    output_dir: Path,
    prefix: str,
    top_n: int = 30,
) -> dict[str, Path]:
    """Export feature-selection stability as PNG, JSON, and HTML."""
    if (
        feature_frequency.empty
        or not {
            "feature",
            "selection_frequency",
        }.issubset(feature_frequency.columns)
    ):
        return {}

    go = _plotly()

    data = (
        feature_frequency
        .sort_values(
            "selection_frequency",
            ascending=False,
        )
        .head(top_n)
        .sort_values("selection_frequency")
    )

    fig, ax = plt.subplots(
        figsize=(9, max(4, 0.28 * len(data)))
    )

    ax.barh(
        data["feature"].astype(str),
        data["selection_frequency"],
    )

    ax.set(
        xlim=(0, 1.05),
        xlabel="Selection frequency",
        title=f"{prefix} — top {len(data)} selected features",
    )

    fig.tight_layout()

    paths = {
        f"feature_frequency_{key}": value
        for key, value in _save_static_figure(
            fig,
            output_dir,
            f"{prefix}_feature_frequency",
        ).items()
    }

    pfig = go.Figure(
        go.Bar(
            x=data["selection_frequency"],
            y=data["feature"].astype(str),
            orientation="h",
        )
    )

    pfig.update_layout(
        title=f"{prefix} — top {len(data)} selected features",
        xaxis_title="Selection frequency",
        xaxis={"range": [0, 1.05]},
    )

    paths.update(
        {
            f"feature_frequency_{key}": value
            for key, value in _save_plotly_figure(
                pfig,
                output_dir,
                f"{prefix}_feature_frequency",
                include_html=True,
            ).items()
        }
    )

    return paths


def _export_confusion_figures(
    counts: pd.DataFrame,
    normalized: pd.DataFrame,
    output_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    """Export confusion matrices as PNG and Plotly JSON only."""
    go = _plotly()

    paths: dict[str, Path] = {}

    for repeat in sorted(counts["repeat"].unique()):
        for table, value_col, suffix, title in (
            (
                counts,
                "count",
                "counts",
                "Sample count",
            ),
            (
                normalized,
                "proportion",
                "normalized",
                "Proportion within actual class",
            ),
        ):
            subset = table.loc[
                table["repeat"] == repeat
            ]

            matrix = (
                subset
                .pivot(
                    index="actual_class",
                    columns="predicted_class",
                    values=value_col,
                )
                .reindex(
                    index=[0, 1],
                    columns=[0, 1],
                )
            )

            values = matrix.to_numpy(dtype=float)

            fig, ax = plt.subplots(
                figsize=(6, 5)
            )

            image = ax.imshow(
                values,
                cmap="Blues",
                vmin=0,
                vmax=(
                    1
                    if suffix == "normalized"
                    else max(1, np.nanmax(values))
                ),
            )

            fig.colorbar(
                image,
                ax=ax,
                label=title,
            )

            for row in range(2):
                for col in range(2):
                    value = values[row, col]

                    if np.isnan(value):
                        label = "NA"
                    elif suffix == "normalized":
                        label = f"{value:.2f}"
                    else:
                        label = str(int(value))

                    ax.text(
                        col,
                        row,
                        label,
                        ha="center",
                        va="center",
                    )

            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["0", "1"],
                yticklabels=["0", "1"],
                xlabel="Predicted class",
                ylabel="Actual class",
                title=(
                    f"{prefix} — repeat {repeat} ({suffix})"
                ),
            )

            stem = (
                f"{prefix}_confusion_matrix_"
                f"{suffix}_repeat_{repeat}"
            )

            static_paths = _save_static_figure(
                fig,
                output_dir,
                stem,
            )

            paths.update(
                {
                    (
                        f"confusion_matrix_{suffix}_"
                        f"repeat_{repeat}_{key}"
                    ): value
                    for key, value in static_paths.items()
                }
            )

            # Confusion matrices do not receive HTML exports.
            pfig = go.Figure(
                go.Heatmap(
                    z=values,
                    x=["Predicted 0", "Predicted 1"],
                    y=["Actual 0", "Actual 1"],
                    colorscale="Blues",
                    zmin=0,
                    zmax=(
                        1
                        if suffix == "normalized"
                        else None
                    ),
                    text=np.array(
                        [
                            [
                                (
                                    "NA"
                                    if np.isnan(value)
                                    else (
                                        f"{value:.2f}"
                                        if suffix == "normalized"
                                        else str(int(value))
                                    )
                                )
                                for value in row
                            ]
                            for row in values
                        ]
                    ),
                    texttemplate="%{text}",
                )
            )

            pfig.update_layout(
                title=(
                    f"{prefix} — confusion matrix, "
                    f"repeat {repeat} ({suffix})"
                )
            )

            paths.update(
                {
                    (
                        f"confusion_matrix_{suffix}_"
                        f"repeat_{repeat}_{key}"
                    ): value
                    for key, value in _save_plotly_figure(
                        pfig,
                        output_dir,
                        stem,
                    ).items()
                }
            )

    return paths


def build_performance_comparison(
    results: Mapping[str, CVResult],
) -> pd.DataFrame:
    """Combine descriptive performance summaries.

    This is a descriptive comparison, not a statistical
    significance test between models.
    """
    if not isinstance(results, Mapping) or not results:
        raise ValueError(
            "results must be a non-empty mapping."
        )

    records = []

    for label, result in results.items():
        clean_label = _validate_label(label)

        _validate_result(result)
        _validate_summary(result.summary)

        method = (
            "nested_cv"
            if isinstance(result, NestedCVResult)
            else "biological_signature_cv"
        )

        for row in result.summary.to_dict("records"):
            record = {
                "analysis": clean_label,
                "method": method,
                "metric": row["metric"],
                "mean": row["mean"],
                "std": row["std"],
                "n_folds": row["n_folds"],
            }

            for optional in (
                "total_folds",
                "coverage",
            ):
                if optional in row:
                    record[optional] = row[optional]

            records.append(record)

    return pd.DataFrame(records)


def build_reporting_tables(
    result: CVResult,
) -> dict[str, pd.DataFrame]:
    """Build all tabular outputs for a CV result."""
    _validate_result(result)
    _validate_summary(result.summary)

    counts, normalized = _build_confusion_matrix_tables(
        result.predictions
    )

    tables = {
        "summary": result.summary.copy(),
        "fold_metrics": result.fold_metrics.copy(),
        "predictions": result.predictions.copy(),
        "feature_frequency": result.feature_frequency.copy(),
        "confusion_matrix_counts": counts,
        "confusion_matrix_normalized": normalized,
    }

    if isinstance(result, NestedCVResult):
        tables["best_parameters"] = (
            result.best_parameters.copy()
        )

    if isinstance(result, SignatureCVResult):
        if not isinstance(
            result.fold_signatures,
            pd.DataFrame,
        ):
            raise TypeError(
                "fold_signatures must be a pandas DataFrame."
            )

        tables["fold_signatures"] = (
            result.fold_signatures.copy()
        )

    return tables


def _build_metadata(
    result: CVResult,
    label: str,
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build metadata describing the analysis and validation."""
    if metadata is not None and not isinstance(
        metadata,
        Mapping,
    ):
        raise TypeError(
            "metadata must be a mapping or None."
        )

    method = (
        "nested_cv"
        if isinstance(result, NestedCVResult)
        else "biological_signature_cv"
    )

    return _json_safe(
        {
            "analysis": label,
            "method": method,
            "n_outer_folds": len(result.fold_metrics),
            "n_prediction_records": len(result.predictions),
            "metrics": (
                result.summary["metric"]
                .dropna()
                .tolist()
            ),
            "positive_class": 1,
            "negative_class": 0,
            "curve_policy": (
                "ROC and precision-recall curves are calculated "
                "separately by repeat; repeats are not pooled."
            ),
            "validation_interpretation": (
                "Internal repeated cross-validation. "
                "Fold-level estimates are dependent when repeated "
                "CV is used. This is not external validation."
            ),
            "metadata": (
                dict(metadata)
                if metadata is not None
                else {}
            ),
        }
    )


def _excel_safe_table(
    table: pd.DataFrame,
) -> pd.DataFrame:
    """Convert complex object values into Excel-safe representations."""
    safe = table.copy()

    for column in safe.columns:
        if safe[column].dtype == "object":
            safe[column] = safe[column].map(
                lambda value: (
                    json.dumps(
                        _json_safe(value),
                        ensure_ascii=False,
                    )
                    if isinstance(
                        value,
                        (dict, list, tuple),
                    )
                    else value
                )
            )

    return safe


def export_cv_report(
    result: CVResult,
    output_dir: str | Path,
    prefix: str,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Export tables, metadata, PNG figures, and Plotly JSON.

    Selected figures also receive interactive HTML:
    - ROC curves
    - Precision-recall curves
    - Feature-selection stability

    Fold metrics, metric summaries, and confusion matrices
    receive PNG and Plotly JSON only.
    """
    _validate_result(result)

    clean_prefix = _validate_prefix(prefix)

    destination = Path(output_dir)

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    tables = build_reporting_tables(result)

    metadata_record = _build_metadata(
        result,
        clean_prefix,
        metadata,
    )

    paths: dict[str, Path] = {}

    # CSV tables.
    for name, table in tables.items():
        path = destination / f"{clean_prefix}_{name}.csv"

        table.to_csv(
            path,
            index=False,
        )

        paths[name] = path

    # Excel workbook.
    workbook = destination / f"{clean_prefix}_report.xlsx"

    with pd.ExcelWriter(
        workbook,
        engine="openpyxl",
    ) as writer:
        for name, table in tables.items():
            _excel_safe_table(table).to_excel(
                writer,
                sheet_name=name[:31],
                index=False,
            )

    paths["workbook"] = workbook

    # JSON metadata.
    metadata_path = (
        destination
        / f"{clean_prefix}_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata_record,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    paths["metadata"] = metadata_path

    # ROC/PR use continuous positive-class scores.
    # These may be probabilities or decision-function margins,
    # depending on the model.
    paths.update(
        _export_roc_and_pr(
            result.predictions,
            destination,
            clean_prefix,
        )
    )

    paths.update(
        _export_metric_figures(
            result.fold_metrics,
            result.summary,
            destination,
            clean_prefix,
        )
    )

    paths.update(
        _export_feature_frequency(
            result.feature_frequency,
            destination,
            clean_prefix,
        )
    )

    paths.update(
        _export_confusion_figures(
            tables["confusion_matrix_counts"],
            tables["confusion_matrix_normalized"],
            destination,
            clean_prefix,
        )
    )

    return paths


def _export_comparison_figures(
    comparison: pd.DataFrame,
    output_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    """Export comparison figures.

    Every metric receives PNG and Plotly JSON.
    Only ROC-AUC and average precision receive HTML.
    """
    go = _plotly()

    paths: dict[str, Path] = {}

    for metric in comparison["metric"].dropna().unique():
        subset = (
            comparison.loc[
                comparison["metric"] == metric
            ]
            .dropna(subset=["mean"])
        )

        if subset.empty:
            continue

        labels = (
            subset["analysis"]
            .astype(str)
            .tolist()
        )

        means = (
            subset["mean"]
            .astype(float)
            .to_numpy()
        )

        stds = (
            pd.to_numeric(
                subset["std"],
                errors="coerce",
            )
            .fillna(0)
            .to_numpy()
        )

        stem = f"{prefix}_{metric}"

        # Static PNG.
        fig, ax = plt.subplots(
            figsize=(max(7, len(labels) * 0.8), 5)
        )

        ax.bar(
            labels,
            means,
            yerr=stds,
            capsize=3,
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Mean outer-fold score")

        ax.set_title(
            f"{metric.replace('_', ' ').title()} comparison"
        )

        ax.tick_params(
            axis="x",
            rotation=35,
        )

        fig.tight_layout()

        paths.update(
            {
                f"comparison_{metric}_{key}": value
                for key, value in _save_static_figure(
                    fig,
                    output_dir,
                    stem,
                ).items()
            }
        )

        # Plotly JSON and selected HTML.
        pfig = go.Figure(
            go.Bar(
                x=labels,
                y=means,
                error_y={
                    "type": "data",
                    "array": stds,
                },
            )
        )

        pfig.update_layout(
            title=(
                f"{metric.replace('_', ' ').title()} comparison"
            ),
            yaxis_title="Mean outer-fold score",
            yaxis={"range": [0, 1.05]},
        )

        include_html = metric in {
            "roc_auc",
            "average_precision",
        }

        paths.update(
            {
                f"comparison_{metric}_{key}": value
                for key, value in _save_plotly_figure(
                    pfig,
                    output_dir,
                    stem,
                    include_html=include_html,
                ).items()
            }
        )

    return paths


def export_comparison_report(
    results: Mapping[str, CVResult],
    output_dir: str | Path,
    prefix: str = "cv_comparison",
) -> dict[str, Path]:
    """Export comparison tables and performance figures."""
    comparison = build_performance_comparison(results)

    clean_prefix = _validate_prefix(prefix)

    destination = Path(output_dir)

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    # CSV.
    csv_path = destination / f"{clean_prefix}.csv"

    comparison.to_csv(
        csv_path,
        index=False,
    )

    # Excel.
    excel_path = destination / f"{clean_prefix}.xlsx"

    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl",
    ) as writer:
        comparison.to_excel(
            writer,
            sheet_name="performance_comparison",
            index=False,
        )

    # JSON.
    json_path = destination / f"{clean_prefix}.json"

    json_path.write_text(
        comparison.to_json(
            orient="records",
            indent=2,
        ),
        encoding="utf-8",
    )

    paths = {
        "comparison_csv": csv_path,
        "comparison_workbook": excel_path,
        "comparison_json": json_path,
    }

    paths.update(
        _export_comparison_figures(
            comparison=comparison,
            output_dir=destination,
            prefix=clean_prefix,
        )
    )

    return paths