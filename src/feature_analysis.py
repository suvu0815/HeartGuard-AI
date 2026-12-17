import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "processed_data.pkl"
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
OUTPUT_DIR = BASE_DIR / "reports" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data and model
data = joblib.load(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Get feature names after preprocessing
preprocessor = data["preprocessor"]
feature_names = preprocessor.get_feature_names_out()

# Get feature importance
importance = model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort features
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES")
print(importance_df.head(10).to_string(index=False))

# Save results
importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# Plot top 10 features
top_features = importance_df.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 10 Heart Attack Risk Prediction Features")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature Analysis Completed Successfully!")