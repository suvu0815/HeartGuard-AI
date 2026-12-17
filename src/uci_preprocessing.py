import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from pathlib import Path

# Load dataset
df = pd.read_csv("data/raw/uci_heart_disease.csv")

# Binary target
df["disease_present"] = (df["num"] > 0).astype(int)

# Separate features and target
X = df.drop(columns=["num", "disease_present"])
y = df["disease_present"]

# Feature groups
numeric_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\n===== UCI PREPROCESSING RESULTS =====")

print("Original Dataset:", X.shape)
print("Training Data:", X_train_processed.shape)
print("Testing Data:", X_test_processed.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nMissing Values After Processing:")
print("Training:", pd.isna(X_train_processed).sum())
print("Testing:", pd.isna(X_test_processed).sum())

# Save separately from Dataset A
Path("data/processed").mkdir(parents=True, exist_ok=True)

joblib.dump({
    "X_train": X_train_processed,
    "X_test": X_test_processed,
    "y_train": y_train,
    "y_test": y_test,
    "preprocessor": preprocessor
}, "data/processed/uci_processed_data.pkl")

print("\nUCI preprocessing completed!")
print("Saved: data/processed/uci_processed_data.pkl")