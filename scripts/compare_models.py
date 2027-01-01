
import argparse, warnings
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from metabolomics.data import (load_data, identify_metabolites,
                               GROUP_COLUMN, PATIENT_ID_COLUMN)

warnings.filterwarnings("ignore", category=FutureWarning)
DATA = "data/CRC raw data for SUR analysis_ updated with patient ID.xlsx"
# Diagnosis and Stage are left out on purpose: they reveal the label
NUMERIC = ["Age at  Consent"]

CATEGORY = ["Gender", "Smoking condition", "Drink   Alcohol?"]
MODELS = {
    "random_forest": (RandomForestClassifier(n_estimators=200, random_state=42),
                      {"model__min_samples_leaf": [1, 5]}),
    "elastic_net": (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000),
                    {"model__C": [0.01, 0.1, 1], "model__l1_ratio": [0.2, 0.8]}),
    "svm_rbf": (SVC(), {"model__C": [0.1, 1, 10]}),
}

def build(model, mets, clinical):
    parts, grid = [], {}
    if mets:
        parts.append(("met", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif))]), mets))
        grid["prep__met__select__k"] = [10, 20, "all"]
    if clinical:
        parts.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC))
        parts.append(("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")), CATEGORY))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)]), grid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results/model_comparison")
    args = ap.parse_args()
    config = {
        "input_dataset": str(Path(args.data)),
        "output_directory": str(Path(args.out)),
        "comparisons": ["C_vs_H", "C_vs_P"],
        "feature_sets": ["clinical", "metabolites", "both"],
        "models": {
            "random_forest": {
                "n_estimators": 200,
                "min_samples_leaf": [1, 5],
                "random_state": 42,
            },
            "elastic_net": {
                "penalty": "elasticnet",
                "solver": "saga",
                "max_iter": 10000,
                "C": [0.01, 0.1, 1],
                "l1_ratio": [0.2, 0.8],
            },
            "svm_rbf": {
                "C": [0.1, 1, 10],
            },
        },
        "cross_validation": {
            "outer_folds": 5,
            "outer_repeats": args.repeats,
            "inner_folds": 4,
            "splitter": "StratifiedGroupKFold",
        },
        "scoring": "roc_auc",
    }

    config_path = Path(args.out) / "model_comparison_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )
    df = load_data(args.data)
    mets = identify_metabolites(df)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORY:
        df[c] = df[c].map(lambda v: str(v).strip(), na_action="ignore").astype(object)
    rows = []
    for pos, neg in [("C", "H"), ("C", "P")]:
        sub = df[df[GROUP_COLUMN].isin([pos, neg])].reset_index(drop=True)
        y = (sub[GROUP_COLUMN] == pos).astype(int)
        g = sub[PATIENT_ID_COLUMN]
        for rep in range(args.repeats):
            outer = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
            for fold, (tr, te) in enumerate(outer.split(sub, y, g)):
                print(f"{pos} vs {neg}: repeat {rep + 1}, fold {fold + 1}", flush=True)
                for features, m, c in [("clinical", [], True), ("metabolites", mets, False),
                                       ("both", mets, True)]:
                    for name, (model, params) in MODELS.items():
                        pipe, grid = build(model, m, c)
                        search = GridSearchCV(
                            pipe, {**grid, **params}, scoring="roc_auc", n_jobs=-1,
                            cv=StratifiedGroupKFold(4, shuffle=True, random_state=rep))
                        search.fit(sub.iloc[tr], y.iloc[tr], groups=g.iloc[tr])
                        X, truth = sub.iloc[te], y.iloc[te]
                        pred = search.predict(X)
                        score = (search.decision_function(X) if name != "random_forest"
                                 else search.predict_proba(X)[:, 1])
                        rows.append({
                            "comparison": f"{pos}_vs_{neg}", "features": features, "model": name,
                            "roc_auc": roc_auc_score(truth, score),
                            "balanced_accuracy": balanced_accuracy_score(truth, pred),
                            "sensitivity": recall_score(truth, pred),
                            "specificity": recall_score(truth, pred, pos_label=0)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(out / "folds.csv", index=False)
    summary = folds.groupby(["comparison", "features", "model"]).agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())

if __name__ == "__main__":
    main()