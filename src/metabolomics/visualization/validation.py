
"""Publication and interactive plots for saved PLS-DA validation results."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.metrics import auc


GROUP_COLORS = {
    "C": "#D62728",
    "H": "#2CA02C",
    "P": "#1F77B4",
}

MODEL_NAMES = {
    "C_vs_H": "C vs H",
    "C_vs_P": "C vs P",
    "H_vs_P": "H vs P",
    "C_H_P": "Multiclass C/H/P",
}


def _save_matplotlib(fig, output_dir, name):
    """Save a Matplotlib figure in publication formats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            output_dir / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def _save_plotly(fig, output_dir, name):
    """Save an interactive Plotly figure."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.write_html(
        output_dir / f"{name}.html",
        include_plotlyjs="cdn",
    )


def _model_dir(root, model, components):
    return Path(root) / model / f"{components}_component"


def _read_bootstrap(root, model, components):
    path = (
        _model_dir(root, model, components)
        / "bootstrap_confidence_intervals.csv"
    )
    return pd.read_csv(path)


def _bootstrap_row(data, metric):
    rows = data.loc[data["metric"] == metric]

    if rows.empty:
        return None

    return rows.iloc[0]


def _format_auc(value):
    return f"AUC = {value:.3f}"


def plot_binary_roc(root, output_dir):
    """Plot binary ROC curves for each comparison and component setting."""

    comparisons = ["C_vs_H", "C_vs_P", "H_vs_P"]

    for model in comparisons:
        fig, ax = plt.subplots(figsize=(7, 6))
        interactive = go.Figure()

        for components in (1, 2):
            folder = _model_dir(root, model, components)
            roc_path = folder / "roc_curve_data.csv"

            if not roc_path.exists():
                continue

            data = pd.read_csv(roc_path)

            fpr = data["false_positive_rate"].to_numpy()
            tpr = data["true_positive_rate"].to_numpy()

            auc_value = auc(fpr, tpr)

            bootstrap = _read_bootstrap(
                root, model, components
            )
            ci = _bootstrap_row(bootstrap, "roc_auc")

            label = (
                f"{components} component(s): "
                f"{_format_auc(auc_value)}"
            )

            if ci is not None:
                label += (
                    f" (95% CI "
                    f"{ci['ci_lower']:.3f}–"
                    f"{ci['ci_upper']:.3f})"
                )

            ax.plot(fpr, tpr, linewidth=2, label=label)

            interactive.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=label,
                )
            )

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="grey",
            label="Chance",
        )

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="False positive rate",
            ylabel="True positive rate",
            title=f"ROC curve: {MODEL_NAMES[model]}",
        )
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.2)

        name = f"roc_{model}"
        _save_matplotlib(fig, Path(output_dir) / "roc_curves", name)

        interactive.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="grey"),
                name="Chance",
            )
        )
        interactive.update_layout(
            title=f"ROC curve: {MODEL_NAMES[model]}",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            template="plotly_white",
        )

        _save_plotly(
            interactive,
            Path(output_dir) / "roc_curves",
            name,
        )


def plot_multiclass_roc(root, output_dir):
    """Plot multiclass one-vs-rest ROC curves."""

    for components in (1, 2):
        folder = _model_dir(root, "C_H_P", components)

        fig, ax = plt.subplots(figsize=(7, 6))
        interactive = go.Figure()

        for group in ("C", "H", "P"):
            path = folder / f"roc_curve_{group}.csv"

            if not path.exists():
                continue

            data = pd.read_csv(path)
            fpr = data["false_positive_rate"].to_numpy()
            tpr = data["true_positive_rate"].to_numpy()
            auc_value = auc(fpr, tpr)

            label = f"{group}: AUC = {auc_value:.3f}"

            ax.plot(
                fpr,
                tpr,
                linewidth=2,
                color=GROUP_COLORS[group],
                label=label,
            )

            interactive.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=label,
                    line=dict(color=GROUP_COLORS[group]),
                )
            )

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="grey",
            label="Chance",
        )

        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="False positive rate",
            ylabel="True positive rate",
            title=f"Multiclass ROC: {components} component(s)",
        )
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2)

        name = f"roc_multiclass_{components}_components"
        _save_matplotlib(
            fig, Path(output_dir) / "roc_curves", name
        )

        interactive.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="grey"),
                name="Chance",
            )
        )
        interactive.update_layout(
            title=f"Multiclass ROC: {components} component(s)",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            template="plotly_white",
        )

        _save_plotly(
            interactive,
            Path(output_dir) / "roc_curves",
            name,
        )

def plot_auc_comparison(root, output_dir):
    """Compare binary and multiclass AUC estimates with bootstrap CIs."""

    records = []

    for model in ("C_vs_H", "C_vs_P", "H_vs_P", "C_H_P"):
        metric = (
            "macro_roc_auc_ovr"
            if model == "C_H_P"
            else "roc_auc"
        )

        for components in (1, 2):
            bootstrap_path = (
                _model_dir(root, model, components)
                / "bootstrap_confidence_intervals.csv"
            )

            if not bootstrap_path.is_file():
                continue

            data = pd.read_csv(bootstrap_path)
            row = _bootstrap_row(data, metric)

            if row is not None:
                records.append({
                    "model": (
                        "Multiclass macro OVR"
                        if model == "C_H_P"
                        else MODEL_NAMES[model]
                    ),
                    "components": components,
                    "estimate": row["estimate"],
                    "lower": row["ci_lower"],
                    "upper": row["ci_upper"],
                })

    if not records:
        print("No matching ROC-AUC bootstrap metrics found.")
        return

    data = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(10, 6))

    models = data["model"].drop_duplicates().tolist()
    positions = np.arange(len(models))
    offsets = {1: -0.12, 2: 0.12}

    for components in (1, 2):
        subset = data[data["components"] == components]

        if subset.empty:
            continue

        y_positions = [
            positions[models.index(model)]
            + offsets[components]
            for model in subset["model"]
        ]

        lower_error = subset["estimate"] - subset["lower"]
        upper_error = subset["upper"] - subset["estimate"]

        ax.errorbar(
            subset["estimate"],
            y_positions,
            xerr=np.vstack([lower_error, upper_error]),
            fmt="o",
            capsize=4,
            label=f"{components} component(s)",
        )

    ax.axvline(
        0.5,
        linestyle="--",
        color="grey",
        label="Chance",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(models)
    ax.set_xlim(0, 1)
    ax.set_xlabel("ROC-AUC (95% bootstrap CI)")
    ax.set_title("PLS-DA ROC-AUC comparison")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    _save_matplotlib(
        fig,
        Path(output_dir) / "performance_metrics",
        "roc_auc_comparison",
    )
def plot_confusion_matrices(root, output_dir):
    """Plot row-normalized confusion matrices."""

    for model in ("C_vs_H", "C_vs_P", "H_vs_P", "C_H_P"):
        for components in (1, 2):
            path = (
                _model_dir(root, model, components)
                / "confusion_matrix.csv"
            )

            if not path.exists():
                continue

            matrix = pd.read_csv(path, index_col=0)
            values = matrix.to_numpy(dtype=float)

            row_totals = values.sum(axis=1, keepdims=True)
            normalized = np.divide(
                values,
                row_totals,
                out=np.zeros_like(values),
                where=row_totals != 0,
            )

            fig, ax = plt.subplots(figsize=(6, 5))
            image = ax.imshow(
                normalized,
                cmap="Blues",
                vmin=0,
                vmax=1,
            )

            ax.set_xticks(range(len(matrix.columns)))
            ax.set_xticklabels(matrix.columns)
            ax.set_yticks(range(len(matrix.index)))
            ax.set_yticklabels(matrix.index)

            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.set_title(
                f"{MODEL_NAMES[model]}: "
                f"{components} component(s)"
            )

            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    ax.text(
                        j, i,
                        f"{int(values[i, j])}\n"
                        f"({normalized[i, j]:.1%})",
                        ha="center",
                        va="center",
                    )

            fig.colorbar(image, ax=ax, label="Proportion")
            name = f"confusion_{model}_{components}_components"

            _save_matplotlib(
                fig,
                Path(output_dir) / "confusion_matrices",
                name,
            )


def plot_vip_stability(root, output_dir, top_n=20):
    """Plot the top VIP features with fold-level variability."""

    for model in ("C_vs_H", "C_vs_P", "H_vs_P", "C_H_P"):
        for components in (1, 2):
            folder = _model_dir(root, model, components)

            path = folder / "vip_stability.csv"

            # Use the corrected multiclass export where available.
            if model == "C_H_P":
                path = (
                    Path(root).parent
                    / "plsda_validation_vip_fixed"
                    / "C_H_P"
                    / f"{components}_component"
                    / "vip_stability.csv"
                )

            if not path.exists():
                print(f"VIP file not found: {path}")
                continue

            data = pd.read_csv(path)

            if "metabolite" not in data.columns:
                print(f"Metabolite names missing: {path}")
                continue

            data = data.sort_values(
                "mean_vip", ascending=False
            ).head(top_n).sort_values("mean_vip")

            variability = (
                "std_vip" if "std_vip" in data.columns
                else "sd_vip"
            )

            fig, ax = plt.subplots(figsize=(9, 8))

            ax.barh(
                data["metabolite"],
                data["mean_vip"],
                xerr=data[variability],
                capsize=3,
            )

            ax.axvline(
                1.0,
                linestyle="--",
                color="red",
                label="VIP = 1",
            )

            ax.set_xlabel("Mean VIP across validation folds")
            ax.set_title(
                f"Top {top_n} VIP features: "
                f"{MODEL_NAMES[model]}, {components} component(s)"
            )
            ax.legend()
            ax.grid(axis="x", alpha=0.2)

            name = f"vip_{model}_{components}_components"

            _save_matplotlib(
                fig,
                Path(output_dir) / "vip_stability",
                name,
            )



def plot_permutation_results(root, output_dir):
    """Plot observed balanced accuracy and Holm-adjusted p-values.

    Binary models use a 0.50 chance reference.
    The three-class model uses a 1/3 chance reference.
    """

    path = Path(root) / "primary_permutation_summary.csv"

    if not path.exists():
        print("Permutation summary not found.")
        return

    data = pd.read_csv(path)

    required_columns = {
        "model",
        "observed_balanced_accuracy",
        "holm_adjusted_pvalue",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Permutation summary is missing columns: {missing}"
        )

    # Assign chance reference according to classification task.
    data["chance_reference"] = data["model"].apply(
        lambda model: 1 / 3 if model == "C_H_P" else 0.5
    )

    data = data.sort_values("observed_balanced_accuracy")

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.barh(
        data["model"],
        data["observed_balanced_accuracy"],
    )

    for bar, pvalue in zip(
        bars,
        data["holm_adjusted_pvalue"],
    ):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"Holm p = {pvalue:.4g}",
            va="center",
            fontsize=9,
        )

    # Binary reference.
    ax.axvline(
        0.5,
        linestyle="--",
        color="grey",
        label="Binary chance reference (0.50)",
    )

    # Multiclass reference.
    ax.axvline(
        1 / 3,
        linestyle=":",
        color="red",
        label="Three-class chance reference (0.333)",
    )

    ax.set_xlim(0, 1)
    ax.set_xlabel("Observed cross-validated balanced accuracy")
    ax.set_title("Primary permutation tests")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    _save_matplotlib(
        fig,
        Path(output_dir) / "permutation_tests",
        "permutation_summary",
    )

    plt.close(fig)



def plot_bootstrap_metric_panels(root, output_dir):
    """
    Plot bootstrap estimates and 95% confidence intervals for:
      1. Binary classification metrics
      2. Multiclass overall metrics
      3. Multiclass class-specific metrics

    Reads existing bootstrap CSV files. Does not rerun validation.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd

    root = Path(root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    binary_models = ["C_vs_H", "C_vs_P", "H_vs_P"]
    components = ["1_component", "2_component"]

    binary_metrics = [
        "accuracy",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "roc_auc",
    ]

    multiclass_metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_roc_auc",
        "weighted_roc_auc",
    ]

    class_metrics = [
        "roc_auc",
        "sensitivity",
        "specificity",
    ]

    def read_metric_rows(model, component, metric_names):
        path = (
            root / model / component /
            "bootstrap_confidence_intervals.csv"
        )

        if not path.exists():
            print(f"Skipping missing file: {path}")
            return []

        df = pd.read_csv(path)
        required = {"metric", "estimate", "ci_lower", "ci_upper"}

        if not required.issubset(df.columns):
            raise ValueError(
                f"Unexpected bootstrap CSV schema in {path}. "
                f"Expected columns: {required}"
            )

        rows = []

        for metric in metric_names:
            matched = df.loc[df["metric"] == metric]

            if matched.empty:
                continue

            row = matched.iloc[0]

            rows.append({
                "label": f"{model.replace('_', ' ')} | "
                         f"{component.replace('_', ' ')}",
                "estimate": float(row["estimate"]),
                "lower": float(row["ci_lower"]),
                "upper": float(row["ci_upper"]),
            })

        return rows

    def draw_metric_figure(model, metric_names, title, filename):
        """
        Each metric receives its own subplot.
        All metrics use a common 0–1 horizontal scale.
        """
        fig, axes = plt.subplots(
            nrows=len(metric_names),
            ncols=1,
            figsize=(11, max(3.2 * len(metric_names), 6)),
            squeeze=False,
        )

        axes = axes.flatten()

        for ax, metric in zip(axes, metric_names):
            rows = []

            for component in components:
                rows.extend(
                    read_metric_rows(model, component, [metric])
                )

            if not rows:
                ax.set_visible(False)
                continue

            labels = [row["label"] for row in rows]
            estimates = [row["estimate"] for row in rows]
            lower = [row["lower"] for row in rows]
            upper = [row["upper"] for row in rows]

            y_positions = list(range(len(rows)))

            left_errors = [
                max(0, estimate - low)
                for estimate, low in zip(estimates, lower)
            ]

            right_errors = [
                max(0, high - estimate)
                for estimate, high in zip(estimates, upper)
            ]

            ax.errorbar(
                estimates,
                y_positions,
                xerr=[left_errors, right_errors],
                fmt="o",
                capsize=4,
                markersize=6,
            )

            ax.set_yticks(y_positions)
            ax.set_yticklabels(labels)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Estimate (95% bootstrap CI)")
            ax.set_title(metric.replace("_", " ").title())
            ax.grid(axis="x", alpha=0.3)
            ax.invert_yaxis()

        fig.suptitle(title, fontsize=15, y=1.002)
        fig.tight_layout()

        _save_matplotlib(fig, output_dir, filename)
        plt.close(fig)

    # ---------------------------------------------------------
    # 1. Binary classification metrics
    # ---------------------------------------------------------
    fig, axes = plt.subplots(
        nrows=len(binary_metrics),
        ncols=1,
        figsize=(12, 4 * len(binary_metrics)),
        squeeze=False,
    )

    for ax, metric in zip(axes.flatten(), binary_metrics):
        rows = []

        for model in binary_models:
            for component in components:
                rows.extend(
                    read_metric_rows(model, component, [metric])
                )

        if not rows:
            ax.set_visible(False)
            continue

        labels = [row["label"] for row in rows]
        estimates = [row["estimate"] for row in rows]
        lower = [row["lower"] for row in rows]
        upper = [row["upper"] for row in rows]

        y = list(range(len(rows)))

        ax.errorbar(
            estimates,
            y,
            xerr=[
                [max(0, e - l) for e, l in zip(estimates, lower)],
                [max(0, u - e) for e, u in zip(estimates, upper)],
            ],
            fmt="o",
            capsize=3,
        )

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Estimate (95% bootstrap CI)")
        ax.set_title(metric.replace("_", " ").title())
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()

    fig.suptitle(
        "Binary PLS-DA: Bootstrap Performance Metrics",
        fontsize=16,
    )
    fig.tight_layout()
    _save_matplotlib(fig, output_dir, "binary_bootstrap_metrics")
    plt.close(fig)

    # ---------------------------------------------------------
    # 2. Multiclass overall metrics
    # ---------------------------------------------------------
    draw_metric_figure(
        model="C_H_P",
        metric_names=multiclass_metrics,
        title="Multiclass PLS-DA: Overall Bootstrap Metrics",
        filename="multiclass_bootstrap_metrics",
    )

    # ---------------------------------------------------------
    # 3. Multiclass class-specific metrics
    # ---------------------------------------------------------
    class_specific_metrics = [
        f"{metric}_{class_name}"
        for metric in class_metrics
        for class_name in ["C", "H", "P"]
    ]

    draw_metric_figure(
        model="C_H_P",
        metric_names=class_specific_metrics,
        title="Multiclass PLS-DA: Class-Specific Bootstrap Metrics",
        filename="multiclass_classwise_bootstrap_metrics",
    )

    print("Bootstrap metric figures generated.")


def generate_validation_figures(root, output_dir):
    """Generate the complete validation figure suite."""

    plot_bootstrap_metric_panels(
    root=root,
    output_dir=output_dir,
)
    root = Path(root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_binary_roc(root, output_dir)
    plot_multiclass_roc(root, output_dir)
    plot_auc_comparison(root, output_dir)
    plot_confusion_matrices(root, output_dir)
    plot_vip_stability(root, output_dir)
    plot_permutation_results(root, output_dir)

    print("\nValidation figures generated.")
    print(f"Output directory: {output_dir}")
