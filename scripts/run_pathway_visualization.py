"""Integrate conventional and network pathway enrichment results."""

import argparse
import json
from pathlib import Path

from metabolomics.pathway.enrichment import (
    load_pathway_enrichment,
    summarize_pathway_enrichment,
)
from metabolomics.pathway.network import (
    load_pathway_network,
    summarize_pathway_network,
)
from metabolomics.pathway.comparison import (
    compare_pathway_analyses,
    summarize_pathway_comparison,
)
from metabolomics.visualization.pathway import save_pathway_figures


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare pathway enrichment sources and generate figures."
    )
    parser.add_argument("--input-enrichment", required=True)
    parser.add_argument("--input-network", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--export-png", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enrichment = load_pathway_enrichment(
        args.input_enrichment, alpha=args.alpha
    )
    network = load_pathway_network(
        args.input_network, alpha=args.alpha
    )

    comparison = compare_pathway_analyses(enrichment, network)

    save_pathway_figures(
        enrichment,
        network,
        output_dir=output_dir,
        top_n=args.top_n,
        export_png=args.export_png,
    )

    comparison.to_csv(
        output_dir / "pathway_comparison.csv", index=False
    )

    summary = {
        "alpha": args.alpha,
        "enrichment": summarize_pathway_enrichment(enrichment),
        "network": summarize_pathway_network(network),
        "comparison": summarize_pathway_comparison(comparison),
    }

    with (output_dir / "pathway_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, default=str)

    print("Pathway analysis completed.")
    print(f"Output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
