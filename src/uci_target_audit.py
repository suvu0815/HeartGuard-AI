import pandas as pd

df = pd.read_csv("data/raw/uci_heart_disease.csv")

# Create binary target
df["disease_present"] = (df["num"] > 0).astype(int)

print("\n===== UCI TARGET AUDIT =====")

print("\n1. ORIGINAL TARGET DISTRIBUTION")
print(df["num"].value_counts().sort_index())

print("\n2. BINARY TARGET DISTRIBUTION")
print(df["disease_present"].value_counts())

print("\n3. BINARY TARGET PERCENTAGE")
print(
    (df["disease_present"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\n4. CATEGORICAL FEATURE DISTRIBUTION")

categorical_cols = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

for col in categorical_cols:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False).sort_index())

print("\n5. NUMERICAL FEATURES BY DISEASE STATUS")

numeric_cols = [
    "age", "trestbps", "chol",
    "thalach", "oldpeak"
]

for col in numeric_cols:
    print(f"\n{col}")
    print(
        df.groupby("disease_present")[col]
        .agg(["mean", "median", "std"])
        .round(2)
    )

print("\nTarget audit completed!")