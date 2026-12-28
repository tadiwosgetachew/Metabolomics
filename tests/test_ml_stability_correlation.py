import numpy as np
import pandas as pd

from metabolomics.machine_learning.correlation import (
    export_spearman_correlations,
    get_stable_metabolites,
)
from metabolomics.machine_learning.datasets import ComparisonDataset
from metabolomics.machine_learning.nested_cv import NestedCVResult
from metabolomics.machine_learning.stability import (
    build_stability_table,
    print_top_stable_features,
    export_stability_report,
)



def make_dataset():
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.lognormal(mean=2.0, sigma=0.5, size=(20, 4)),
        columns=[
            "Metabolite_A",
            "Metabolite_B",
            "Metabolite_C",
            "Metabolite_D",
        ],
    )

    y = pd.Series(
        [0] * 10 + [1] * 10,
        name="target",
    )

    patient_ids = pd.Series(
        [f"P{i}" for i in range(20)],
        name="patient_id",
    )

    return ComparisonDataset(
        X=X,
        y=y,
        patient_ids=patient_ids,
        comparison="C_vs_H",
        positive_group="C",
        negative_group="H",
    )


def make_result():
    feature_frequency = pd.DataFrame({
        "feature": ["Metabolite_A", "Metabolite_B", "Metabolite_C"],
        "selected_folds": [3, 2, 1],
        "selection_frequency": [1.0, 2 / 3, 1 / 3],
    })

    return NestedCVResult(
        fold_metrics=pd.DataFrame({"roc_auc": [0.8, 0.9, 0.85]}),
        predictions=pd.DataFrame(),
        feature_frequency=feature_frequency,
        best_parameters=pd.DataFrame(),
        summary=pd.DataFrame(),
    )


def test_build_stability_table():
    result = make_result()

    stability = build_stability_table(result)

    assert len(stability) == 3
    assert stability.iloc[0]["feature"] == "Metabolite_A"
    assert stability.iloc[0]["selection_frequency"] == 1.0
    assert stability.iloc[0]["total_outer_folds"] == 3


def test_print_top_stable_features(capsys):
    result = make_result()
    stability = build_stability_table(result)

    print_top_stable_features(stability, top_n=2)

    output = capsys.readouterr().out

    assert "Metabolite_A" in output
    assert "Metabolite_B" in output


def test_export_stability_report(tmp_path):
    result = make_result()

    paths = export_stability_report(
        result,
        tmp_path,
        "test_analysis",
        top_n=2,
    )

    assert paths["stability_csv"].exists()
    assert paths["stability_png"].exists()
    assert paths["stability_svg"].exists()


def test_get_stable_metabolites():
    frequency = pd.DataFrame({
        "feature": ["A", "B", "C"],
        "selection_frequency": [1.0, 0.7, 0.2],
    })

    selected = get_stable_metabolites(
        frequency,
        available_features=["A", "B", "C"],
        top_n=2,
        min_frequency=0.5,
    )

    assert selected == ["A", "B"]


def test_export_spearman_correlations(tmp_path):
    dataset = make_dataset()

    frequency = pd.DataFrame({
        "feature": [
            "Metabolite_A",
            "Metabolite_B",
            "Metabolite_C",
        ],
        "selection_frequency": [1.0, 0.8, 0.6],
    })

    paths = export_spearman_correlations(
        dataset=dataset,
        feature_frequency=frequency,
        output_dir=tmp_path,
        prefix="test_analysis",
        top_n=3,
    )

    assert "pooled_correlation_csv" in paths
    assert "C_correlation_csv" in paths
    assert "H_correlation_csv" in paths

    for path in paths.values():
        assert path.exists()