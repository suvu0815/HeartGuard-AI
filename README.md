HeartGuard AI

Explainable AI-Based Heart Disease Prediction System

1. Project Overview

HeartGuard AI is a machine learning-based research application designed to predict the presence of heart disease using patient health information.

The application uses two machine learning classification algorithms:

- Logistic Regression
- Random Forest

It also integrates SHAP (SHapley Additive exPlanations) to provide model explainability and help understand which input features influence predictions.

This project is developed for educational and research purposes.

2. Dataset Information

The project uses the UCI Heart Disease Cleveland Dataset.

- Total records: 303
- Original input features: 13
- Original target column: "num"
- Binary target: "disease_present = (num > 0)"
- Target classes:
  - 0: Disease Not Present
  - 1: Disease Present

The dataset contains a small number of missing values, which are handled during preprocessing.

3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- SHAP
- Matplotlib
- Seaborn
- SciPy
- UCI Machine Learning Repository

4. Main Features

- Patient health information input form
- Heart disease prediction using Logistic Regression
- Heart disease prediction using Random Forest
- Model probability display
- SHAP-based explainability dashboard
- Feature importance analysis
- Model performance comparison
- Confusion matrix visualization
- ROC curve comparison
- Research limitations and dataset information

5. Model Performance

The following results were obtained from the preliminary test-set evaluation using 61 test samples.

Metric| Logistic Regression| Random Forest
Accuracy| 88.52%| 88.52%
Precision| 83.87%| 81.82%
Recall| 92.86%| 96.43%
F1-score| 88.14%| 88.52%
ROC-AUC| 96.65%| 94.64%

Five-fold cross-validation ROC-AUC:

- Logistic Regression: 0.9021 ± 0.0142
- Random Forest: 0.8987 ± 0.0282

These are preliminary experimental results from a small dataset and should not be interpreted as evidence of clinical reliability.

6. SHAP Explainability

SHAP is used to understand how individual features contribute to model predictions.

The project includes:

- SHAP summary plots
- SHAP feature importance analysis
- Logistic Regression feature contribution analysis
- Random Forest feature contribution analysis
- Comparison of feature importance rankings

SHAP explanations describe model behavior and do not establish causal relationships between features and heart disease.

7. Project Structure

Heart_Failure_AI_/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── reports/
│   └── figures/
│
├── src/
│
├── .venv/
│
├── eda.py
├── README.md
└── requirements.txt

8. Installation and Setup

Step 1: Clone or Download the Repository

Download the project or clone the repository.

Step 2: Create and Activate Virtual Environment (Optional)

python -m venv .venv

Windows PowerShell:

.venv\Scripts\Activate.ps1

Step 3: Install Dependencies

pip install -r requirements.txt

Step 4: Run the Streamlit Application

streamlit run app/app.py

Step 5: Open the Application

Open the local URL displayed in the terminal, usually:

http://localhost:8501

9. Research Limitations

- The UCI Cleveland dataset contains only 303 records.
- The test set contains only 61 samples.
- The models have not undergone external clinical validation.
- Model probabilities are not medically calibrated risk estimates.
- The results may vary with different train-test splits.
- SHAP explanations indicate model behavior, not causation.
- The application is not suitable for real-world medical decision-making.

10. Conclusion

HeartGuard AI demonstrates the application of machine learning and explainable AI techniques to a heart disease classification research problem.

By combining Logistic Regression, Random Forest, and SHAP explanations, the project provides an interactive platform for exploring model predictions, performance, and feature contributions.

Further research using larger datasets, external validation, and clinical collaboration would be necessary before considering any real-world medical application.

11. Disclaimer

HeartGuard AI is strictly an educational and research project.

It is not a medical diagnostic tool and must not be used to diagnose, treat, or assess an individual's medical condition.

Its predictions and probabilities must not replace professional medical advice, clinical evaluation, or emergency medical care.