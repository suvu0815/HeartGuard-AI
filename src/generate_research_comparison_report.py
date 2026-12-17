from pathlib import Path
from datetime import date
import pandas as pd

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"
REPORT_DIR.mkdir(exist_ok=True)

# Load SHAP comparison data
comparison_file = FIGURE_DIR / "shap_model_comparison.csv"

if not comparison_file.exists():
    raise FileNotFoundError(
        f"Missing file: {comparison_file}"
    )

comparison = pd.read_csv(comparison_file)

required_columns = [
    "Feature",
    "Mean_Absolute_SHAP_LR",
    "Mean_Absolute_SHAP_RF",
    "LR_Rank",
    "RF_Rank"
]

if not all(col in comparison.columns for col in required_columns):
    raise ValueError("SHAP comparison CSV has unexpected columns.")

lr_top = comparison.sort_values("LR_Rank").head(10)
rf_top = comparison.sort_values("RF_Rank").head(10)

spearman = comparison[
    ["LR_Rank", "RF_Rank"]
].corr(method="spearman").iloc[0, 1]

lr_text = "\n".join(
    f"{i}. {row.Feature}: {row.Mean_Absolute_SHAP_LR:.6f}"
    for i, row in enumerate(lr_top.itertuples(), 1)
)

rf_text = "\n".join(
    f"{i}. {row.Feature}: {row.Mean_Absolute_SHAP_RF:.6f}"
    for i, row in enumerate(rf_top.itertuples(), 1)
)

comparison_text = "\n".join(
    f"{row.Feature}: LR Rank={row.LR_Rank}, "
    f"RF Rank={row.RF_Rank}"
    for row in comparison.sort_values("LR_Rank").itertuples()
)

report = f"""
============================================================
       HEART HEALTH DATASET - RESEARCH COMPARISON REPORT
============================================================

Report Date: {date.today().strftime('%d %B %Y')}

1. PROJECT OVERVIEW
-------------------
This project compares two publicly available datasets
for heart-health-related machine learning classification.

Dataset A:
Heart Attack Prediction Dataset

Dataset B:
UCI Heart Disease Dataset (Cleveland)

IMPORTANT:
These datasets have different prediction targets.
Their model scores must not be treated as a direct
head-to-head comparison of the same prediction task.


2. DATASET A - HEART ATTACK RISK
--------------------------------
File:
data/raw/heart_attack_prediction_cleaned.csv

Shape: 8756 rows, 22 columns
Input Features: 21
Target: heart_attack_risk

Target Distribution:
Class 0: 5620 (64.18%)
Class 1: 3136 (35.82%)

Data Quality:
Missing Values: 0
Duplicate Rows: 0

Feature Relationship Findings:
- Numeric correlations with target were very small.
- Highest observed positive correlation:
  Cholesterol = 0.0196
- Mutual information values were low.
- Permutation test did not show statistically
  significant evidence of predictive information.

Model Results:
Dummy Baseline:
Accuracy = 0.642
ROC-AUC = 0.500

Logistic Regression:
Accuracy = 0.491
ROC-AUC = 0.5004
5-Fold CV ROC-AUC = 0.4976 +/- 0.0088

Random Forest:
Accuracy = 0.617
ROC-AUC = 0.4983
5-Fold CV ROC-AUC = 0.5124 +/- 0.0131

Interpretation:
The tested models showed little detectable ability
to distinguish target classes using this dataset.
Further investigation of dataset provenance,
feature definitions and target-generation methods
is recommended.


3. DATASET B - UCI HEART DISEASE
--------------------------------
File:
data/raw/uci_heart_disease.csv

Source:
https://archive.ics.uci.edu/dataset/45/heart+disease

Shape: 303 rows, 14 columns
Input Features: 13
Original Target: num

Binary Target:
0 = No heart disease
1 = Heart disease present (num > 0)

Binary Target Distribution:
No disease: 164 (54.13%)
Disease present: 139 (45.87%)

Data Quality:
Missing Values: 6 cells
ca: 4
thal: 2

Duplicate Rows: 0

Feature Relationship Findings:
- oldpeak correlation: +0.4245
- thalach correlation: -0.4172
- age correlation: +0.2231
- trestbps correlation: +0.1508
- chol correlation: +0.0852

These are observed associations, not causal effects.


4. UCI MODEL PERFORMANCE
------------------------
Validation:
Stratified 80/20 train-test split
Random state = 42
5-fold Stratified Cross-Validation

Dummy Baseline:
Accuracy = 0.5410
Precision = 0.0000
Recall = 0.0000
F1-score = 0.0000
ROC-AUC = 0.5000

Logistic Regression:
Accuracy = 0.8852
Precision = 0.8387
Recall = 0.9286
F1-score = 0.8814
ROC-AUC = 0.9665
5-Fold CV ROC-AUC = 0.9021
CV Standard Deviation = 0.0142

Confusion Matrix:
[[28, 5],
 [ 2,26]]

Random Forest:
Accuracy = 0.8852
Precision = 0.8182
Recall = 0.9643
F1-score = 0.8852
ROC-AUC = 0.9464
5-Fold CV ROC-AUC = 0.8987
CV Standard Deviation = 0.0282

Confusion Matrix:
[[27, 6],
 [ 1,27]]


5. COMPARATIVE ANALYSIS
-----------------------
Dataset A showed very weak predictive performance.

Dataset B showed stronger preliminary performance.

The targets and tasks differ, so scores are not
directly comparable.


6. MODEL SELECTION
------------------
Primary model for Dataset B:
Logistic Regression

Reasons:
- Higher test ROC-AUC.
- Slightly higher cross-validation ROC-AUC.
- Lower CV standard deviation.

Comparative model:
Random Forest

Reason:
- Higher test recall.
- Only one false negative in the test set.

These results are preliminary.


7. LIMITATIONS
--------------
1. UCI dataset contains only 303 records.
2. Test set contains only 61 records.
3. Results depend on one train-test split.
4. Cross-validation uses a small dataset.
5. Dataset A requires further provenance investigation.
6. Neither model is clinically validated.
7. Results must not be used for diagnosis or treatment.


8. CONCLUSION
-------------
Dataset A did not show meaningful predictive performance
in the tested experiments.

Dataset B showed promising preliminary performance
with Logistic Regression and Random Forest.

Further validation is necessary.

This is an educational research project, not a
clinical diagnostic system.


9. SHAP EXPLAINABILITY ANALYSIS
--------------------------------

Method:
Mean Absolute SHAP values were calculated using
the test-set SHAP values for both trained models.

Number of encoded features: {len(comparison)}

LOGISTIC REGRESSION - TOP 10 FEATURES
-------------------------------------
{lr_text}

RANDOM FOREST - TOP 10 FEATURES
-------------------------------
{rf_text}

MODEL RANK COMPARISON
---------------------
{comparison_text}

SPEARMAN RANK CORRELATION
-------------------------
Spearman correlation = {spearman:.4f}

Interpretation:
The positive rank correlation indicates substantial
agreement between the feature rankings of the two models.

The feature ca_0.0 ranked first in both models.

However, differences were observed:
- thal_3.0 ranked second in Random Forest.
- cp_4.0 ranked second in Logistic Regression.
- age ranked seventh in Random Forest and twenty-second
  in Logistic Regression.

These differences indicate that the models assign
different relative importance to some encoded features.

SCIENTIFIC LIMITATIONS OF SHAP
------------------------------
1. SHAP explains model predictions, not causation.
2. Feature importance does not establish clinical risk.
3. Encoded categorical features represent individual
   categories rather than complete original variables.
4. Raw SHAP magnitudes should not be directly compared
   across models without considering output scales.
5. Results are based on a small UCI dataset.

The SHAP findings should be interpreted as model-specific
explanations and require external validation.


============================================================
END OF REPORT
============================================================
"""

output_file = REPORT_DIR / "research_comparison_report.txt"
output_file.write_text(report, encoding="utf-8")

print("Updated Research Comparison Report created!")
print("Saved at:", output_file)
print("Report size:", output_file.stat().st_size, "bytes")
print("SHAP features:", len(comparison))
print("Spearman rank correlation:", round(spearman, 4))