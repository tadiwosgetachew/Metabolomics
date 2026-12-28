
"""Machine-learning tools for metabolomics analysis."""

from metabolomics.machine_learning.datasets import (
    ComparisonDataset,
    prepare_comparison_dataset,
    prepare_comparison_from_loaded_data,
)

from metabolomics.machine_learning.pipelines import (
    build_classifier_pipeline,
    get_selected_feature_names,
)

from .nested_cv import NestedCVResult, run_nested_cross_validation


from metabolomics.machine_learning.signatures import (
    BiologicalSignatureResult,
    EmptyBiologicalSignatureError,
    select_biological_signature,
)

from metabolomics.machine_learning.signature_cv import (
    SignatureCVResult,
    run_signature_cross_validation,
)

from metabolomics.machine_learning.reporting import (
    build_performance_comparison,
    build_reporting_tables,
    export_comparison_report,
    export_cv_report,
)

__all__ = [
    "ComparisonDataset",
    "prepare_comparison_dataset",
    "prepare_comparison_from_loaded_data",
    "build_classifier_pipeline",
    "get_selected_feature_names",
    "NestedCVResult",
    "run_nested_cross_validation",
    "BiologicalSignatureResult",
    "EmptyBiologicalSignatureError",
    "select_biological_signature",
    "SignatureCVResult",
    "run_signature_cross_validation",
    "build_performance_comparison",
    "build_reporting_tables",
    "export_comparison_report",
    "export_cv_report",
]
