import argparse

import pytest

from scripts.run_machine_learning import build_run_configuration


@pytest.fixture
def default_args():
    return argparse.Namespace(
        smoke_test=False,
        target_sensitivity=0.90,
        comparisons=["C_vs_H", "C_vs_P"],
        selections=["select_k_best", "all_features"],
        models=["random_forest", "svm", "elastic_net"],
        random_state=42,
        n_jobs=1,
    )


def test_full_run_configuration_uses_five_calibration_splits(
    default_args,
):
    configuration = build_run_configuration(default_args)

    assert configuration["nested_cv"]["calibration_splits"] == 5
    assert configuration["nested_cv"]["outer_splits"] == 5
    assert configuration["nested_cv"]["outer_repeats"] == 3
    assert configuration["nested_cv"]["inner_splits"] == 4


def test_smoke_test_configuration_uses_two_calibration_splits(
    default_args,
):
    default_args.smoke_test = True

    configuration = build_run_configuration(default_args)

    assert configuration["nested_cv"]["calibration_splits"] == 2
    assert configuration["nested_cv"]["outer_splits"] == 2
    assert configuration["nested_cv"]["outer_repeats"] == 1
    assert configuration["nested_cv"]["inner_splits"] == 2