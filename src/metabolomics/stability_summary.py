"""Merge feature selection frequencies across methods into one table per comparison.

Run from the repo root: python -m metabolomics.stability_summary
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

ML_DIR = Path("results/machine_learning")
ASSOCIATION_CSV = Path("results/association/logistic_associations.csv")
OUTPUT_DIR = Path("results/stability")
STABLE = 0.8  # selected in at least 80% of outer folds


def nested_frequencies(comparison):
    """Selection frequency per metabolite for each nested-CV method."""
    columns = {}
    for folder in sorted((ML_DIR / comparison).glob("nested_cv_*")):
        if folder.name.endswith("all_features") or "all_features_" in folder.name:
            continue  # keeps every metabolite, so frequency is always 1
        files = list(folder.glob("*_feature_frequency.csv"))
        if files:
            table = pd.read_csv(files[0]).set_index("feature")
            columns[folder.name.replace("nested_cv_", "")] = table["selection_frequency"]
    return columns


def signature_frequencies(comparison):
    """Selection frequency and fold-to-fold overlap for the biological signature."""
    files = list((ML_DIR / comparison / "biological_signature_cv").glob("*_fold_signatures.csv"))
    if not files:
        return None, None
    table = pd.read_csv(files[0])
    chosen = table[table["signature_selected"].astype(bool)]
    n_folds = table[["fold", "repeat"]].drop_duplicates().shape[0]
    frequency = chosen.groupby("metabolite").size() / n_folds
    sets = [set(g["metabolite"]) for _, g in chosen.groupby(["repeat", "fold"])]
    jaccard = [len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a | b]
    return frequency, (sum(jaccard) / len(jaccard) if jaccard else float("nan"))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    association = pd.read_csv(ASSOCIATION_CSV) if ASSOCIATION_CSV.exists() else None
    for comparison in ("C_vs_H", "C_vs_P"):
        columns = nested_frequencies(comparison)
        signature, jaccard = signature_frequencies(comparison)
        if signature is not None:
            columns["biological_signature"] = signature
        if not columns:
            print(f"{comparison}: no results found")
            continue
        table = pd.DataFrame(columns).fillna(0.0)
        table.index.name = "metabolite"
        table["mean_frequency"] = table.mean(axis=1)
        table["methods_stable"] = (table.drop(columns="mean_frequency") >= STABLE).sum(axis=1)
        if association is not None:
            adjusted = association[(association.comparison == comparison)
                                   & (association.model == "adjusted")].set_index("metabolite")
            table = table.join(adjusted[["odds_ratio", "ci_low", "ci_high", "fdr"]]
                               .rename(columns={"fdr": "association_fdr"}))
        table = table.sort_values(["methods_stable", "mean_frequency"], ascending=False)
        table.round(3).to_csv(OUTPUT_DIR / f"{comparison}_consensus.csv")
        print(f"\n{comparison}: {len(columns)} methods, "
              f"{int((table.methods_stable == len(columns)).sum())} metabolites stable in all")
        if jaccard is not None:
            print(f"  biological signature: mean fold-to-fold Jaccard = {jaccard:.2f}")
        show = [c for c in ("mean_frequency", "methods_stable", "odds_ratio", "association_fdr")
                if c in table.columns]
        print(table[show].head(15).round(2).to_string())


if __name__ == "__main__":
    main()