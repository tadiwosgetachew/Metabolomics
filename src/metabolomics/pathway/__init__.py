
"""Pathway analysis utilities.

Provides functions for:
- Metabolite set enrichment analysis (MSEA)
- Conventional pathway enrichment
- Functional pathway network analysis
- Comparative pathway analysis
"""

# Metabolite set enrichment analysis
from .msea import (
    load_msea_results,
    validate_msea_results,
    prepare_msea_results,
    compare_msea_results,
    summarize_msea_results,
)

# Conventional pathway enrichment
from .enrichment import (
    load_pathway_enrichment,
    summarize_pathway_enrichment,
)

# Functional pathway network analysis
from .network import (
    load_pathway_network,
    summarize_pathway_network,
)

# Cross-analysis pathway comparison
from .comparison import (
    compare_pathway_analyses,
    summarize_pathway_comparison,
)

__all__ = [
    # MSEA
    "load_msea_results",
    "validate_msea_results",
    "prepare_msea_results",
    "compare_msea_results",
    "summarize_msea_results",

    # Conventional pathway enrichment
    "load_pathway_enrichment",
    "summarize_pathway_enrichment",

    # Functional pathway network
    "load_pathway_network",
    "summarize_pathway_network",

    # Comparative pathway analysis
    "compare_pathway_analyses",
    "summarize_pathway_comparison",
]
