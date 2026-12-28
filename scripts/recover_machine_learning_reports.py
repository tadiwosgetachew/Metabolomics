
"""Recover machine-learning reports from existing CSV results.

This utility does not train or refit any models.
Original results are preserved. Reconstructed reports are written
under results/machine_learning/recovered_reports/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from metabolomics.machine_learning.reporting import (
    _export_roc_and_pr,
    _export_metric_figures,
    _export_feature_frequency,
    _export_confusion_figures,
    _export_comparison_figures,
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = ROOT / "results" / "machine_learning"
RECOVERY_ROOT = RESULTS_ROOT / "recovered_reports"

LOGGER = logging.getLogger("report_recovery")


def read_csv(path: Path) -> pd.DataFrame | None:
    """Read an existing CSV, returning None when unavailable."""
    if not path.exists():
        return None

    return pd.read_csv(path)



def export_workbook(
    source_dir: Path,
    prefix: str,
    output_path: Path,
) -> None:
    """Combine existing CSV tables into an Excel workbook."""
    csv_files = sorted(source_dir.glob("*.csv"))

    if not csv_files:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for csv_path in csv_files:
            if csv_path.stem.endswith("_best_parameters"):
                table = pd.read_csv(
                    csv_path,
                    header=None,
                    names=["fold", "repeat", "parameters"],
                )
            else:
                table = pd.read_csv(csv_path)

            sheet_name = csv_path.stem

            if sheet_name.startswith(prefix + "_"):
                sheet_name = sheet_name[len(prefix) + 1:]

            sheet_name = sheet_name[:31] or "results"

            base_name = sheet_name
            counter = 1

            while sheet_name in used_names:
                suffix = f"_{counter}"
                sheet_name = base_name[:31 - len(suffix)] + suffix
                counter += 1

            used_names.add(sheet_name)

            table.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False,
            )



def recover_analysis(prediction_file: Path) -> dict:
    """Recover figures and workbook for one saved CV analysis."""
    source_dir = prediction_file.parent
    prefix = prediction_file.stem.removesuffix("_predictions")

    output_dir = RECOVERY_ROOT / source_dir.relative_to(RESULTS_ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)

    recovered: dict[str, str] = {}
    errors: list[str] = []

    predictions = pd.read_csv(prediction_file)

    # ROC and precision-recall curves.
    try:
        paths = _export_roc_and_pr(
            predictions,
            output_dir,
            prefix,
        )
        recovered.update({k: str(v) for k, v in paths.items()})
    except Exception as exc:
        errors.append(f"ROC/PR: {exc}")

    # Fold metrics and summary figures.
    fold_metrics = read_csv(
        source_dir / f"{prefix}_fold_metrics.csv"
    )
    summary = read_csv(
        source_dir / f"{prefix}_summary.csv"
    )

    if fold_metrics is not None and summary is not None:
        try:
            paths = _export_metric_figures(
                fold_metrics,
                summary,
                output_dir,
                prefix,
            )
            recovered.update({k: str(v) for k, v in paths.items()})
        except Exception as exc:
            errors.append(f"Metric figures: {exc}")

    # Feature-selection frequency.
    feature_frequency = read_csv(
        source_dir / f"{prefix}_feature_frequency.csv"
    )

    if feature_frequency is not None:
        try:
            paths = _export_feature_frequency(
                feature_frequency,
                output_dir,
                prefix,
            )
            recovered.update({k: str(v) for k, v in paths.items()})
        except Exception as exc:
            errors.append(f"Feature frequency: {exc}")

    # Confusion matrices.
    counts = read_csv(
        source_dir / f"{prefix}_confusion_matrix_counts.csv"
    )
    normalized = read_csv(
        source_dir / f"{prefix}_confusion_matrix_normalized.csv"
    )

    if counts is not None and normalized is not None:
        try:
            paths = _export_confusion_figures(
                counts,
                normalized,
                output_dir,
                prefix,
            )
            recovered.update({k: str(v) for k, v in paths.items()})
        except Exception as exc:
            errors.append(f"Confusion figures: {exc}")

    # Workbook containing all CSV tables in the original directory.
    workbook = output_dir / f"{prefix}_recovered_report.xlsx"

    try:
        export_workbook(
            source_dir,
            prefix,
            workbook,
        )
        recovered["workbook"] = str(workbook)
    except Exception as exc:
        errors.append(f"Workbook: {exc}")

    return {
        "analysis": prefix,
        "source": str(source_dir),
        "recovery_directory": str(output_dir),
        "recovered_files": recovered,
        "errors": errors,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    RECOVERY_ROOT.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []

    prediction_files = sorted(
        path
        for path in RESULTS_ROOT.rglob("*_predictions.csv")
        if RECOVERY_ROOT not in path.parents
    )

    LOGGER.info(
        "Found %d prediction files.",
        len(prediction_files),
    )

    for index, prediction_file in enumerate(prediction_files, start=1):
        LOGGER.info(
            "[%d/%d] Recovering %s",
            index,
            len(prediction_files),
            prediction_file,
        )

        try:
            record = recover_analysis(prediction_file)
        except Exception as exc:
            record = {
                "analysis": prediction_file.stem,
                "source": str(prediction_file.parent),
                "recovered_files": {},
                "errors": [str(exc)],
            }

        manifest.append(record)

        LOGGER.info(
            "Recovered %d files; errors: %d",
            len(record["recovered_files"]),
            len(record["errors"]),
        )

        for error in record["errors"]:
            LOGGER.error("%s", error)

    # Recover the combined comparison report.
    comparison_file = (
        RESULTS_ROOT / "comparison" / "all_model_comparisons.csv"
    )

    comparison_record = {
        "analysis": "all_model_comparisons",
        "recovered_files": {},
        "errors": [],
    }

    if comparison_file.exists():
        comparison_dir = RECOVERY_ROOT / "comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)

        try:
            comparison = pd.read_csv(comparison_file)

            paths = _export_comparison_figures(
                comparison,
                comparison_dir,
                "all_model_comparisons",
            )

            comparison_record["recovered_files"].update(
                {k: str(v) for k, v in paths.items()}
            )

            workbook = comparison_dir / "all_model_comparisons.xlsx"

            with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
                comparison.to_excel(
                    writer,
                    sheet_name="performance_comparison",
                    index=False,
                )

            comparison_record["recovered_files"]["workbook"] = str(workbook)

        except Exception as exc:
            comparison_record["errors"].append(str(exc))

    manifest.append(comparison_record)

    manifest_path = RECOVERY_ROOT / "recovery_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_files = sum(
        len(record["recovered_files"])
        for record in manifest
    )

    total_errors = sum(
        len(record["errors"])
        for record in manifest
    )

    LOGGER.info("=" * 60)
    LOGGER.info("REPORT RECOVERY FINISHED")
    LOGGER.info("Recovered files: %d", total_files)
    LOGGER.info("Errors: %d", total_errors)
    LOGGER.info("Manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
