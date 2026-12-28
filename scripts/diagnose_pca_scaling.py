
from metabolomics.data import load_metabolomics_data
from metabolomics.exploratory import run_pca

DATA_PATH = "data/processed/metabolomics_224_samples.xlsx"

dataset = load_metabolomics_data(DATA_PATH)
X = dataset["X"]

result = run_pca(
    X,
    n_components=5,
    scaling="pareto",
    missing_strategy="raise",
)

print("\nRAW DATA")
print("Minimum:", X.min().min())
print("Maximum:", X.max().max())
print("Mean:", X.mean().mean())
print("Median:", X.median().median())

print("\nPARETO-TRANSFORMED DATA")
T = result.transformed_data

print("Minimum:", T.min().min())
print("Maximum:", T.max().max())
print("Mean:", T.mean().mean())
print("Median:", T.median().median())

print("\nTRANSFORMED FEATURE STANDARD DEVIATIONS")
print(T.std(ddof=0).describe())

print("\nSCALING DIVISORS")
print(result.scaler.scale_[:10])

print("\nPCA EXPLAINED VARIANCE")
print(result.explained_variance)
