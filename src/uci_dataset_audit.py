import pandas as pd
from pathlib import Path

df = pd.read_csv("data/raw/uci_heart_disease.csv")

print("\n===== UCI DATASET AUDIT =====")

# 1. Basic information
print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. DATA TYPES")
print(df.dtypes)

# 2. Missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

print("\nTotal Missing:", df.isnull().sum().sum())

# 3. Duplicate rows
print("\n4. DUPLICATE ROWS")
print(df.duplicated().sum())

# 4. Statistical summary
print("\n5. NUMERICAL SUMMARY")
print(df.describe().round(2))

# 5. Unique values
print("\n6. UNIQUE VALUES")
for col in df.columns:
    print(f"{col}: {df[col].nunique()}")

# 6. Target distribution
print("\n7. TARGET DISTRIBUTION")
print(df["num"].value_counts().sort_index())

print("\nTARGET PERCENTAGE")
print((df["num"].value_counts(normalize=True).sort_index() * 100).round(2))

# 7. Check missing rows
print("\n8. ROWS WITH MISSING VALUES")
print(df[df.isnull().any(axis=1)])

# 8. Save report
Path("reports").mkdir(exist_ok=True)

with open("reports/uci_dataset_audit.txt", "w", encoding="utf-8") as f:
    f.write("UCI HEART DISEASE DATASET AUDIT\n\n")
    f.write(f"Shape: {df.shape}\n\n")
    f.write("Data Types:\n")
    f.write(str(df.dtypes))
    f.write("\n\nMissing Values:\n")
    f.write(str(df.isnull().sum()))
    f.write(f"\n\nDuplicates: {df.duplicated().sum()}")
    f.write("\n\nStatistical Summary:\n")
    f.write(str(df.describe()))
    f.write("\n\nTarget Distribution:\n")
    f.write(str(df["num"].value_counts().sort_index()))

print("\nAudit report saved successfully!")