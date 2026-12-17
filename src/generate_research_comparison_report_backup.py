from pathlib import Path
from datetime import date

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

report = """
============================================================
       HEART HEALTH DATASET - RESEARCH COMPARISON REPORT
============================================================

Report Date: 10 December 2026

1. PROJECT OVERVIEW
-------------------
This project compares two publicly available datasets
for understanding machine learning performance in
heart-health-related classification tasks.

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
- Numeric correlations with the target were very small.
- Highest observed positive correlation:
  Cholesterol = 0.0196
- Other correlations were also close to zero.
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
to distinguish the target classes using this dataset.
The results raise concerns about the dataset's
predictive usefulness for this task.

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
- ca: 4
- thal: 2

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
Validation Method:
- Stratified 80/20 train-test split
- Random state = 42
- 5-fold Stratified Cross-Validation
- Preprocessing included inside the ML pipeline
  to avoid cross-validation preprocessing leakage.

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
5-Fold CV ROC-AUC = 0.9025
CV Standard Deviation = 0.0144

Confusion Matrix:
[[28, 5],
 [ 2,26]]

Random Forest:
Accuracy = 0.8852
Precision = 0.8182
Recall = 0.9643
F1-score = 0.8852
ROC-AUC = 0.9464
5-Fold CV ROC-AUC = 0.8985
CV Standard Deviation = 0.0294

Confusion Matrix:
[[27, 6],
 [ 1,27]]


5. COMPARATIVE ANALYSIS
-----------------------
Dataset A:
- Larger dataset.
- No missing values or duplicate rows.
- Very weak observed target relationships.
- Tested models performed close to random discrimination.

Dataset B:
- Much smaller dataset.
- Six missing cells in the original data.
- Stronger observed associations for some features.
- Both ML models performed substantially better than
  the dummy baseline in the current validation.

Important:
Dataset A predicts heart_attack_risk.
Dataset B predicts heart disease presence.
The tasks, target definitions and feature sets differ.
Therefore, their scores are not directly comparable.


6. MODEL SELECTION
------------------
Primary model for Dataset B:
Logistic Regression

Reasons:
- Higher test ROC-AUC (0.9665).
- Slightly higher cross-validation ROC-AUC (0.9025).
- Lower CV standard deviation (0.0144).

Comparative model:
Random Forest

Reason:
- Higher test recall (0.9643).
- Only one false negative in the test set.

These results are preliminary and require further
validation before making strong conclusions.


7. LIMITATIONS
--------------
1. UCI dataset contains only 303 records.
2. The test set contains only 61 records.
3. Results depend on one train-test split.
4. Cross-validation is based on a small dataset.
5. Dataset A's source definitions and data-generation
   process require further investigation.
6. Neither model is clinically validated.
7. Prediction results must not be used for diagnosis
   or treatment decisions.


8. CONCLUSION
-------------
The experiments show different levels of predictive
performance across the two datasets.

Dataset A did not show meaningful predictive performance
in the tested experiments.

Dataset B showed promising preliminary performance
with Logistic Regression and Random Forest.

However, the datasets address different classification
tasks, and further validation is necessary.

This project is an educational and research-oriented
machine learning study, not a clinical diagnostic system.


============================================================
END OF REPORT
============================================================
"""

output_file = REPORT_DIR / "research_comparison_report.txt"
output_file.write_text(report, encoding="utf-8")

print("Research Comparison Report created successfully!")
print("Saved at:", output_file)
print("Report size:", output_file.stat().st_size, "bytes")