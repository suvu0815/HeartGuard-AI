import pandas as pd
from ucimlrepo import fetch_ucirepo
from pathlib import Path

print("Starting dataset download...")

# Download Heart Failure dataset 
heart_failure = fetch_ucirepo(id=519)

df = heart_failure.data.original.copy()

# Convert column names to lowercase
df.columns = [col.strip().lower() for col in df.columns]

# Creat folder to save the dataset
output_folder = Path("data/raw")
output_folder.mkdir(parents=True, exist_ok=True)

# Save the dataset to a csv file
output_file = output_folder / "heart_failure.csv"
df.to_csv(output_file, index=False)

print("\nDataset downloaded successfully!")

print("\nFirst 5 records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumns names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["death_event"].value_counts())

print("\nFile saveed at:", output_file)