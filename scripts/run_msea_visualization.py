"""Generate MSEA visualizations from MetaboAnalyst results."""

import argparse
from pathlib import Path

from metabolomics.pathway.msea import load_msea_results
from metabolomics.visualization.msea import save_msea_figures


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate MSEA pathway visualizations."
    )
    parser.add_argument("--input-ch", required=True)
    parser.add_argument("--input-cp", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top-n", type=int, default=25)
    parser.add_argument(
        "--export-png",
        action="store_true",
        help="Also export static PNG figures.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_ch = load_msea_results(args.input_ch, alpha=args.alpha)
    results_cp = load_msea_results(args.input_cp, alpha=args.alpha)

    save_msea_figures(
        results_ch,
        results_cp,
        output_dir=output_dir,
        top_n=args.top_n,
        export_png=args.export_png,
    )

    print("MSEA visualization completed.")
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
