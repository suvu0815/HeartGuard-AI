import pandas as pd
import numpy as np
from pathlib import Path

# Load dataset
df = pd.read_csv(
    "data/raw/heart_attack_prediction_cleaned.csv"
)

target = "heart_attack_risk"

print("\n========== DATASET AUDIT ==========")

# 1. Basic information
print("\n1. DATASET INFORMATION")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nData Types:")
print(df.dtypes)

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate records
print("\n3. DUPLICATES")
print("Duplicate rows:", df.duplicated().sum())

# 4. Target validation
print("\n4. TARGET VALIDATION")
print(df[target].value_counts(dropna=False))
print("\nTarget Percentage:")
print(df[target].value_counts(normalize=True) * 100)

# 5. Unique values
print("\n5. UNIQUE VALUES")
print(df.nunique())

# 6. Numerical statistics
print("\n6. NUMERICAL STATISTICS")
print(df.describe().T)

# 7. Categorical statistics
print("\n7. CATEGORICAL FEATURES")
print(df.select_dtypes(
    include=["object", "category"]
).describe().T)

# 8. Binary column validation
print("\n8. BINARY FEATURE CHECK")

binary_columns = [
    "diabetes",
    "family_history",
    "smoking",
    "obesity",
    "alcohol_consumption",
    "previous_heart_problems",
    "medication_use",
    target
]

for col in binary_columns:
    print(col, sorted(df[col].dropna().unique()))

# 9. Potential invalid ranges
print("\n9. RANGE CHECK")

range_rules = {
    "age": (18, 120),
    "heart_rate": (30, 220),
    "bmi": (10, 80),
    "stress_level": (1, 10),
    "sleep_hours_per_day": (0, 24),
    "physical_activity_days_per_week": (0, 7),
    "exercise_hours_per_week": (0, 168),
    "sedentary_hours_per_day": (0, 24)
}

for col, (low, high) in range_rules.items():
    invalid = df[
        (df[col] < low) | (df[col] > high)
    ]

    print(
        f"{col}: {len(invalid)} suspicious records"
    )

# 10. Save audit report
Path("reports").mkdir(exist_ok=True)

with open(
    "reports/dataset_audit.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("DATASET AUDIT\n")
    f.write(str(df.describe(include="all").T))
    f.write("\n\nMissing Values:\n")
    f.write(str(df.isnull().sum()))
    f.write("\n\nTarget Distribution:\n")
    f.write(str(df[target].value_counts()))

print("\nAudit report saved!")
print("reports/dataset_audit.txt")
print("\n========== AUDIT COMPLETED ==========")