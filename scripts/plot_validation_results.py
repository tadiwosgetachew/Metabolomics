
from pathlib import Path

from metabolomics.visualization.validation import (
    generate_validation_figures,
)


ROOT = Path(__file__).resolve().parents[1]

VALIDATION_DIR = ROOT / "results" / "plsda_validation_full"

FIGURE_DIR = VALIDATION_DIR / "figures"


if __name__ == "__main__":
    generate_validation_figures(
        root=VALIDATION_DIR,
        output_dir=FIGURE_DIR,
    )
