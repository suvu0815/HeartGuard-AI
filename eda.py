
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

print("Starting Heart Attack Risk EDA...")

# 1. Load Dataset
df = pd.read_csv("data/raw/heart_attack_prediction_cleaned.csv")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# 2. Basic Information
print("\nDataset Information:")
df.info()

# 3. Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 5. Statistical Summary
print("\nStatistical Summary:")
print(df.describe(include="all"))

# 6. Target Distribution
target = "heart_attack_risk"

print("\nHeart Attack Risk Distribution:")
print(df[target].value_counts())

print("\nTarget Percentage:")
print(df[target].value_counts(normalize=True) * 100)

# 7. Outlier Detection
print("\nOutlier Detection:")

numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = ((df[col] < lower) | (df[col] > upper)).sum()

    print(f"{col}: {outliers} outliers")

# 8. Output Folder
output_folder = Path("reports/figures")
output_folder.mkdir(parents=True, exist_ok=True)

# 9. Target Distribution Plot
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x=target)
plt.title("Heart Attack Risk Distribution")
plt.xlabel("Heart Attack Risk")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(output_folder / "target_distribution.png")
plt.close()

# 10. Correlation Heatmap
plt.figure(figsize=(14, 10))

corr = df.select_dtypes(include=np.number).corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(output_folder / "correlation_heatmap.png")
plt.close()

# 11. Age Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="age", kde=True)
plt.title("Patient Age Distribution")
plt.tight_layout()
plt.savefig(output_folder / "age_distribution.png")
plt.close()

# 12. Outlier Analysis
plt.figure(figsize=(15, 7))

sns.boxplot(data=df.select_dtypes(include=np.number))

plt.xticks(rotation=45)
plt.title("Numerical Features - Outlier Analysis")
plt.tight_layout()
plt.savefig(output_folder / "outlier_analysis.png")
plt.close()

# 13. Categorical Feature Analysis
categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

for col in categorical_columns:
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=col)
    plt.title(f"{col} Distribution")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_folder / f"{col}_distribution.png")
    plt.close()

print("\nEDA Completed Successfully!")
print("All graphs saved in reports/figures/")
