import pandas as pd
import numpy as np
from pathlib import Path

df = pd.read_csv(
    "data/raw/heart_attack_prediction_cleaned.csv"
)

target = "heart_attack_risk"

print("\n===== TARGET RELATIONSHIP AUDIT =====")

# 1. Numerical feature comparison
numeric_cols = df.select_dtypes(
    include=["number"]
).columns.drop(target)

print("\n1. NUMERICAL FEATURES BY TARGET")

for col in numeric_cols:
    group = df.groupby(target)[col].agg(
        ["mean", "median", "std"]
    )

    print(f"\nFeature: {col}")
    print(group.round(3))

# 2. Categorical target relationship
categorical_cols = ["sex", "diet"]

print("\n2. CATEGORICAL TARGET RATES")

for col in categorical_cols:
    print(f"\nFeature: {col}")

    result = pd.crosstab(
        df[col],
        df[target],
        normalize="index"
    ) * 100

    print(result.round(2))

# 3. Numerical correlation
print("\n3. TARGET CORRELATION")

correlation = (
    df.select_dtypes(include=["number"])
    .corr()[target]
    .drop(target)
    .sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )
)

print(correlation.round(4))

# 4. Save report
Path("reports").mkdir(exist_ok=True)

with open(
    "reports/target_relationship_audit.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("TARGET RELATIONSHIP AUDIT\n\n")
    f.write("CORRELATION:\n")
    f.write(str(correlation.round(4)))

    for col in categorical_cols:
        f.write(f"\n\n{col} TARGET RATES:\n")
        f.write(str(
            pd.crosstab(
                df[col],
                df[target],
                normalize="index"
            ) * 100
        ))

print("\nReport saved successfully!")