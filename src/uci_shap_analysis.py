import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

FIGURE_DIR = Path("reports/figures")
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("data/raw/uci_heart_disease.csv")

df["disease_present"] = (df["num"] > 0).astype(int)

X = df.drop(columns=["num", "disease_present"])
y = df["disease_present"]

# --------------------------------------------------
# 3. FEATURE DEFINITIONS
# --------------------------------------------------

numeric_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 5. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 6. FIT PREPROCESSOR ON TRAINING DATA ONLY
# --------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# Convert sparse matrices to dense arrays if necessary
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_processed = np.asarray(X_train_processed)
X_test_processed = np.asarray(X_test_processed)

print("\n===== SHAP DATA INFORMATION =====")
print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)
print("Number of features:", len(feature_names))

# --------------------------------------------------
# 7. TRAIN MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )
}

# --------------------------------------------------
# 8. SHAP ANALYSIS
# --------------------------------------------------

for name, model in models.items():

    print("\n======================================")
    print("MODEL:", name)
    print("======================================")

    model.fit(X_train_processed, y_train)

    # Save new model separately; old models remain untouched
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(
        model,
        MODEL_DIR / f"uci_{safe_name}_shap.pkl"
    )

    # SHAP explainer
    explainer = shap.Explainer(
        model,
        X_train_processed,
        feature_names=list(feature_names)
    )

    shap_values = explainer(X_test_processed)

    # Handle binary classification output
    values = shap_values.values
    base_values = shap_values.base_values

    if values.ndim == 3:
        values = values[:, :, 1]

    if np.ndim(base_values) == 2:
        base_values = base_values[:, 1]

    explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=X_test_processed,
        feature_names=list(feature_names)
    )

    # Mean absolute SHAP importance
    importance = np.abs(values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": importance
    })

    importance_df = importance_df.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string(index=False))

    # Save importance CSV
    importance_df.to_csv(
        FIGURE_DIR / f"{safe_name}_shap_importance.csv",
        index=False
    )

    # SHAP Bar Plot
    plt.figure()
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title(f"{name} - SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / f"{safe_name}_shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # SHAP Beeswarm Plot
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title(f"{name} - SHAP Summary")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / f"{safe_name}_shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("SHAP plots saved successfully!")

print("\n======================================")
print("SHAP ANALYSIS COMPLETED!")
print("======================================")
print("Output folder:", FIGURE_DIR)