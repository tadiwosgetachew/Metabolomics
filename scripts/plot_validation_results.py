"""Generate figures from PLS-DA validation results."""

import argparse
from pathlib import Path

from metabolomics.visualization.validation import (
    generate_validation_figures,
)


def main():
    parser = argparse.ArgumentParser(
        description="Plot PLS-DA validation results."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    generate_validation_figures(
        root=args.input_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
