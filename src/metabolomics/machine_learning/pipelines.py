
"""Leakage-safe preprocessing and classifier pipeline factories."""

from typing import Literal

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SelectionStrategy = Literal[
    "select_k_best",
    "rfe",
    "select_k_best_rfe",
    "all_features",
    "narrow_panel",
]

VALID_STRATEGIES = {
    "select_k_best",
    "rfe",
    "select_k_best_rfe",
    "all_features",
    "narrow_panel",
}

VALID_MODELS = {
    "random_forest",
    "svm",
    "elastic_net",
}


def build_classifier_pipeline(
    n_features: int,
    selection: SelectionStrategy,
    k_features: int | None = None,
    n_features_to_select: int | None = None,
    random_state: int = 42,
    rf_n_estimators: int = 300,
    rfe_n_estimators: int = 100,
    rfe_step: int = 3,
    model: str = "random_forest",
) -> Pipeline:
    """Build a leakage-safe preprocessing and classification pipeline.

    All learned preprocessing and feature-selection operations remain
    inside the sklearn pipeline and are therefore fitted separately
    within each training partition.

    Supported classifiers:
        random_forest: Random Forest classifier.
        svm: RBF-kernel support vector classifier.
        elastic_net: Elastic Net logistic regression.

    Supported selection strategies:
        select_k_best: Univariate SelectKBest.
        all_features: Retain every input feature.
        rfe: Legacy Random Forest recursive feature elimination.
        select_k_best_rfe: Legacy sequential selection.
        narrow_panel: Legacy fixed-size SelectKBest panel.

    Random Forest does not require standardisation. SVM and Elastic Net
    receive median imputation followed by standardisation.

    No logarithmic transformation is applied automatically. Such a
    transformation must be justified by the input data and configured
    explicitly in a future preprocessing step.
    """
    if not isinstance(n_features, int) or isinstance(n_features, bool):
        raise TypeError("n_features must be an integer.")

    if n_features < 1:
        raise ValueError("n_features must be positive.")

    if selection not in VALID_STRATEGIES:
        raise ValueError(
            f"Unsupported selection strategy {selection!r}. "
            f"Choose from {sorted(VALID_STRATEGIES)}."
        )

    if model not in VALID_MODELS:
        raise ValueError(
            f"Unsupported model {model!r}. "
            f"Choose from {sorted(VALID_MODELS)}."
        )

    if not isinstance(random_state, int) or random_state < 0:
        raise ValueError("random_state must be a non-negative integer.")

    if not isinstance(rf_n_estimators, int) or rf_n_estimators < 1:
        raise ValueError("rf_n_estimators must be a positive integer.")

    if not isinstance(rfe_n_estimators, int) or rfe_n_estimators < 1:
        raise ValueError("rfe_n_estimators must be a positive integer.")

    if not isinstance(rfe_step, int) or rfe_step < 1:
        raise ValueError("rfe_step must be a positive integer.")

    uses_filter = selection in {
        "select_k_best",
        "select_k_best_rfe",
        "narrow_panel",
    }

    uses_rfe = selection in {
        "rfe",
        "select_k_best_rfe",
    }

    if model != "random_forest" and uses_rfe:
        raise ValueError(
            "RFE is only supported with the random_forest model."
        )

    if uses_filter:
        if not isinstance(k_features, int) or isinstance(k_features, bool):
            raise ValueError(
                "k_features must be an integer for this strategy."
            )

        if not 1 <= k_features <= n_features:
            raise ValueError(
                f"k_features must be between 1 and {n_features}."
            )

    if uses_rfe:
        if (
            not isinstance(n_features_to_select, int)
            or isinstance(n_features_to_select, bool)
        ):
            raise ValueError(
                "n_features_to_select must be an integer for this strategy."
            )

        maximum_rfe_features = (
            k_features
            if selection == "select_k_best_rfe"
            else n_features
        )

        if not 1 <= n_features_to_select <= maximum_rfe_features:
            raise ValueError(
                "n_features_to_select must be between 1 and "
                f"{maximum_rfe_features}."
            )

    steps = [
        (
            "imputer",
            SimpleImputer(strategy="median"),
        )
    ]

    if model in {"svm", "elastic_net"}:
        steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    if uses_filter:
        steps.append(
            (
                "select_k_best",
                SelectKBest(
                    score_func=f_classif,
                    k=k_features,
                ),
            )
        )

    if uses_rfe:
        rfe_estimator = RandomForestClassifier(
            n_estimators=rfe_n_estimators,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=1,
        )

        steps.append(
            (
                "rfe",
                RFE(
                    estimator=rfe_estimator,
                    n_features_to_select=n_features_to_select,
                    step=rfe_step,
                ),
            )
        )

    if model == "svm":
        classifier = SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=random_state,
        )

    elif model == "elastic_net":
        classifier = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            class_weight="balanced",
            max_iter=10000,
            random_state=random_state,
        )

    else:
        classifier = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=1,
        )

    steps.append(("classifier", classifier))

    return Pipeline(steps)


def get_selected_feature_names(
    fitted_pipeline: Pipeline,
    feature_names,
) -> list[str]:
    """Return the original feature names retained by a fitted pipeline.

    For the all_features strategy, all input feature names are returned.
    For SelectKBest and RFE, the names are mapped back to their original
    input-column positions.
    """
    if not isinstance(fitted_pipeline, Pipeline):
        raise TypeError("fitted_pipeline must be a sklearn Pipeline.")

    names = np.asarray(feature_names, dtype=object)

    if names.ndim != 1:
        raise ValueError("feature_names must be one-dimensional.")

    if len(names) == 0:
        raise ValueError("feature_names cannot be empty.")

    if len(set(names.tolist())) != len(names):
        raise ValueError("feature_names must be unique.")

    steps = fitted_pipeline.named_steps

    if "imputer" not in steps:
        raise ValueError("Pipeline does not contain the expected imputer.")

    imputer = steps["imputer"]

    if not hasattr(imputer, "statistics_"):
        raise ValueError("Pipeline must be fitted before extracting features.")

    if len(names) != len(imputer.statistics_):
        raise ValueError(
            "Number of feature names does not match the input feature count."
        )

    selected_indices = np.arange(len(names))

    if "select_k_best" in steps:
        selector = steps["select_k_best"]

        if not hasattr(selector, "get_support"):
            raise ValueError("SelectKBest step has not been fitted.")

        selected_indices = selected_indices[selector.get_support()]

    if "rfe" in steps:
        selector = steps["rfe"]

        if not hasattr(selector, "get_support"):
            raise ValueError("RFE step has not been fitted.")

        rfe_mask = selector.get_support()

        if len(rfe_mask) != len(selected_indices):
            raise ValueError(
                "RFE feature count does not match the preceding selector."
            )

        selected_indices = selected_indices[rfe_mask]

    return names[selected_indices].tolist()
