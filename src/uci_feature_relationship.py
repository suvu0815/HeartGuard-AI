import pandas as pd
from pathlib import Path

df = pd.read_csv("data/raw/uci_heart_disease.csv")
df["disease_present"] = (df["num"] > 0).astype(int)

print("\n===== UCI FEATURE RELATIONSHIP AUDIT =====")

# 1. Numerical feature correlation
numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]

print("\n1. NUMERICAL FEATURE CORRELATION")
correlation = df[numeric_cols + ["disease_present"]].corr()["disease_present"]
print(correlation.drop("disease_present").sort_values(
    key=lambda x: x.abs(), ascending=False
).round(4))

# 2. Categorical target rates
categorical_cols = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

print("\n2. CATEGORICAL TARGET RATES")

for col in categorical_cols:
    print(f"\nFeature: {col}")
    rates = pd.crosstab(
        df[col],
        df["disease_present"],
        normalize="index"
    ) * 100
    print(rates.round(2))

# 3. Save report
Path("reports").mkdir(exist_ok=True)

with open("reports/uci_feature_relationship.txt", "w", encoding="utf-8") as f:
    f.write("UCI FEATURE RELATIONSHIP AUDIT\n\n")
    f.write("NUMERICAL CORRELATION:\n")
    f.write(str(correlation.drop("disease_present").round(4)))

    for col in categorical_cols:
        f.write(f"\n\n{col} TARGET RATES:\n")
        rates = pd.crosstab(
            df[col], df["disease_present"], normalize="index"
        ) * 100
        f.write(str(rates.round(2)))

print("\nReport saved successfully!")