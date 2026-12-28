
"""Generate MSEA visualizations from the original MetaboAnalyst results."""

from pathlib import Path

from metabolomics.pathway.msea import (
    load_msea_results,
    prepare_msea_results,
)
from metabolomics.visualization.msea import save_msea_figures


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results" / "figures" / "msea"


def main():

    file_ch = DATA_DIR / "msea_ora_result_C_vs_H_blood.csv"
    file_cp = DATA_DIR / "msea_ora_result_C_vs_P_blood.csv"

    results_ch = prepare_msea_results(
        load_msea_results(file_ch)
    )

    results_cp = prepare_msea_results(
        load_msea_results(file_cp)
    )

    save_msea_figures(
        results_ch,
        results_cp,
        output_dir=OUTPUT_DIR,
        top_n=25,
    )

    print("\nMSEA visualization completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
