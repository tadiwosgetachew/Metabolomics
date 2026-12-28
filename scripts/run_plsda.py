
from pathlib import Path

from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_plsda

DATA_PATH = Path("data/processed/metabolomics_224_samples.xlsx")


def main():
    data = load_metabolomics_data(DATA_PATH)

    X = data["X"]
    groups = data["groups"]

    print(f"Samples: {X.shape[0]}")
    print(f"Metabolites: {X.shape[1]}")
    print("\nGroup counts:")
    print(groups.value_counts().sort_index())

    assert X.index.equals(groups.index), "Sample and group indexes do not align."

    result = run_plsda(
        X,
        groups,
        n_components=2,
        scaling="standard",
        missing_strategy="mean",
    )

    print("\nPLS-DA results")
    print("----------------")
    print("Score matrix:", result.scores.shape)
    print("Loading matrix:", result.loadings.shape)
    print("VIP scores:", result.vip_scores.shape)
    print("Classes:", result.class_labels)

    print("\nTop 15 VIP metabolites:")
    print(result.vip_scores.head(15).to_string())

    assert result.scores.shape[0] == X.shape[0]
    assert result.loadings.shape[0] == X.shape[1]
    assert result.vip_scores.shape[0] == X.shape[1]
    assert result.vip_scores.notna().all()
    assert result.vip_scores.index.is_unique

    print("\nPLS-DA smoke test passed.")


if __name__ == "__main__":
    main()
