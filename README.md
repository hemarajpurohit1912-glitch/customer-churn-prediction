# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn.

The project demonstrates a complete ML workflow, including data preprocessing, exploratory analysis, model comparison, evaluation, testing, model persistence, and an interactive Streamlit application.

---

## Project Overview

Customer churn is a major business challenge for subscription-based companies.

The objective of this project is to build a machine learning model that identifies customers who are likely to leave a telecom service.

The model can help businesses:

- Identify customers at higher risk of churn
- Understand customer retention challenges
- Prioritize retention efforts
- Support data-driven customer engagement strategies

---

## Dataset

The project uses the Telco Customer Churn dataset.

The dataset contains customer demographic information, account information, subscribed services, payment details, and the target variable `Churn`.

After cleaning:

- **7,032 customer records**
- **19 predictive features**
- **26.58% churn rate**

---

## Machine Learning Approach

The project follows a structured machine learning workflow:

1. Data loading
2. Data cleaning
3. Duplicate removal
4. Data type conversion
5. Target encoding
6. Train/test split
7. Numerical feature preprocessing
8. Categorical feature encoding
9. Model training
10. Model comparison
11. Model evaluation
12. Model persistence
13. Interactive prediction using Streamlit

---

## Models Evaluated

Two classification algorithms were evaluated:

### Logistic Regression

Used as an interpretable baseline classification model.

### Random Forest

Used as a nonlinear ensemble model capable of capturing more complex relationships between features.

---

## Model Performance

The models were evaluated using a stratified 20% test set.

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | **80.38%** | **60.80%** | **83.59%** |
| Random Forest | 79.40% | 57.00% | 83.20% |

### Final Model

**Logistic Regression** was selected as the final model because it achieved the highest ROC-AUC score:

**ROC-AUC: 0.8359**

Additional test-set metrics:

| Metric | Score |
|---|---:|
| Accuracy | 80.38% |
| Precision | 64.85% |
| Recall | 57.22% |
| F1-Score | 60.80% |
| ROC-AUC | 83.59% |

---

## Confusion Matrix

The final model produced the following confusion matrix:

```text
[[917, 116],
 [160, 214]]