import pandas as pd
from pathlib import Path
from ucimlrepo import fetch_ucirepo

print("Downloading UCI Heart Disease Dataset...")

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features
y = heart_disease.data.targets

df = pd.concat([X, y], axis=1)

Path("data/raw").mkdir(parents=True, exist_ok=True)

df.to_csv("data/raw/uci_heart_disease.csv", index=False)

print("\nDownload Complete!")
print("Dataset Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["num"].value_counts(dropna=False).sort_index())