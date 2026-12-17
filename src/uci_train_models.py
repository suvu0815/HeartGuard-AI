import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from pathlib import Path

# Load processed data
data = joblib.load("data/processed/uci_processed_data.pkl")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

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

Path("reports").mkdir(exist_ok=True)

with open("reports/uci_model_results.txt", "w") as report:

    for name, model in models.items():

        print(f"\n===== {name} =====")


        model.fit(X_train, y_train)

        if name == "Logistic Regression":joblib.dump(model, "models/uci_logistic_regression.pkl")
        else:
            joblib.dump(model, "models/uci_random_forest.pkl")
            
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc"
        )

        results = f"""
Model: {name}
Accuracy: {accuracy:.4f}
Precision: {precision:.4f}
Recall: {recall:.4f}
F1 Score: {f1:.4f}
ROC-AUC: {auc:.4f}
5-Fold CV ROC-AUC Mean: {cv_scores.mean():.4f}
5-Fold CV ROC-AUC Std: {cv_scores.std():.4f}

Confusion Matrix:
{confusion_matrix(y_test, y_pred)}

Classification Report:
{classification_report(y_test, y_pred, zero_division=0)}
"""

        print(results)
        report.write(results)

print("\nModel training and evaluation completed!")
print("Report saved: reports/uci_model_results.txt")