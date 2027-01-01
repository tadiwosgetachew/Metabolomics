
import argparse
import json
from pathlib import Path

from metabolomics.data import (
    GROUP_COLUMN,
    PATIENT_ID_COLUMN,
    load_metabolomics_data,
)
from metabolomics.exploratory import run_plsda


def main():
    parser = argparse.ArgumentParser(
        description="Run exploratory PLS-DA analysis."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the processed metabolomics dataset.",
    )
    parser.add_argument("--group-column", default=GROUP_COLUMN)
    parser.add_argument(
        "--patient-id-column",
        default=PATIENT_ID_COLUMN,
    )
    parser.add_argument("--scores-output", type=Path, required=True)
    parser.add_argument("--loadings-output", type=Path, required=True)
    parser.add_argument("--vip-output", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, required=True)

    args = parser.parse_args()

    input_path = args.input

    for output_path in (
        args.scores_output,
        args.loadings_output,
        args.vip_output,
        args.config_output,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    data = load_metabolomics_data(
        input_path,
        group_column=args.group_column,
        patient_id_column=args.patient_id_column,
    )

    X = data["X"]
    groups = data["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")
    print("\nGroup counts:")
    print(groups.value_counts().sort_index())

    assert X.index.equals(groups.index), "Sample and group indexes do not align."

    result = run_plsda(
        X,
        groups,
        n_components=2,
        scaling="standard",
        missing_strategy="mean",
    )

    # Save PLS-DA scores with sample group labels.
    scores = result.scores.copy()
    scores.insert(
        0,
        args.group_column,
        groups.reindex(scores.index),
    )
    scores.index.name = "sample_id"
    scores.to_csv(args.scores_output)

    # Save PLS-DA loadings.
    result.loadings.to_csv(args.loadings_output)

    # Save VIP scores.
    result.vip_scores.to_csv(
        args.vip_output,
        header=True,
    )

    # Save analysis configuration.
    config = {
        "input_file": str(input_path),
        "n_samples": int(X.shape[0]),
        "n_metabolites": int(X.shape[1]),
        "n_components": 2,
        "scaling": "standard",
        "missing_strategy": "mean",
        "class_labels": [
            str(label) for label in result.class_labels
        ],
        "groups": {
            str(group): int(count)
            for group, count in groups.value_counts().sort_index().items()
        },
    }

    args.config_output.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nPLS-DA results")
    print("----------------")
    print("Score matrix:", result.scores.shape)
    print("Loading matrix:", result.loadings.shape)
    print("VIP scores:", result.vip_scores.shape)
    print("Classes:", result.class_labels)

    print("\nTop 15 VIP metabolites:")
    print(result.vip_scores.head(15).to_string())

    assert result.scores.shape[0] == X.shape[0]
    assert result.loadings.shape[0] == X.shape[1]
    assert result.vip_scores.shape[0] == X.shape[1]
    assert result.vip_scores.notna().all()
    assert result.vip_scores.index.is_unique

    print("\nPLS-DA smoke test passed.")


if __name__ == "__main__":
    main()
