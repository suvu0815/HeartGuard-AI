import os
import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    accuracy_score, precision_score,
    recall_score, f1_score
)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "uci_processed_data.pkl")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORT_DIR, exist_ok=True)

# Load UCI dataset
data = joblib.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

# Load correct UCI models
models = {
    "Logistic Regression": joblib.load(
        os.path.join(MODEL_DIR, "uci_logistic_regression.pkl")
    ),
    "Random Forest": joblib.load(
        os.path.join(MODEL_DIR, "uci_random_forest.pkl")
    )
}

# Generate predictions
predictions = {}
probabilities = {}

for name, model in models.items():
    predictions[name] = model.predict(X_test)
    probabilities[name] = model.predict_proba(X_test)[:, 1]

# 1. ROC Curve Comparison
plt.figure(figsize=(9, 7))

for name in models:
    fpr, tpr, _ = roc_curve(y_test, probabilities[name])
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{name} (AUC = {roc_auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - UCI Heart Disease")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "uci_roc_curve_comparison.png"),
    dpi=300
)
plt.close()

# 2. Model Performance Comparison
metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
results = {}

for name in models:
    y_pred = predictions[name]

    results[name] = [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred, zero_division=0),
        recall_score(y_test, y_pred, zero_division=0),
        f1_score(y_test, y_pred, zero_division=0)
    ]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(x - width/2, results["Logistic Regression"],
        width, label="Logistic Regression")
plt.bar(x + width/2, results["Random Forest"],
        width, label="Random Forest")

plt.xticks(x, metrics)
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Model Performance Comparison - UCI Heart Disease")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "uci_model_performance_comparison.png"),
    dpi=300
)
plt.close()

# 3. Confusion Matrix Comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, name in zip(axes, models):
    cm = confusion_matrix(y_test, predictions[name])

    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=14)

fig.colorbar(image, ax=axes.ravel().tolist())
fig.suptitle("Confusion Matrix Comparison - UCI Heart Disease")
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "uci_confusion_matrix_comparison.png"),
    dpi=300
)
plt.close()

print("\n======================================")
print("RESEARCH GRAPHS GENERATED SUCCESSFULLY")
print("======================================")
print("1. uci_roc_curve_comparison.png")
print("2. uci_model_performance_comparison.png")
print("3. uci_confusion_matrix_comparison.png")
print("\nSaved inside reports folder.")