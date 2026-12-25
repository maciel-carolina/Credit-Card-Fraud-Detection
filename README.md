# Credit-Card-Fraud-Detection
Credit Card Fraud Detection using Machine Learning, with data preprocessing, imbalanced data handling, and model comparison (Logistic Regression, Random Forest, and XGBoost). Includes performance evaluation, hyperparameter tuning, and SHAP explainability.

## Project Overview

This project applies Machine Learning techniques to identify fraudulent credit card transactions. The main challenge is dealing with a highly imbalanced dataset, where legitimate transactions significantly outnumber fraudulent ones.

The goal is to develop and compare classification models, evaluate their performance, and identify strategies to improve fraud detection.

## Dataset

The project uses the [Credit Card Fraud Detection Dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).

The dataset contains anonymized credit card transactions, including:
- **Time:** Time elapsed between each transaction and the first transaction.
- **Amount:** Transaction amount.
- **V1–V28:** Anonymized features obtained through PCA transformation.
- **Class:** Target variable (0 = Legitimate transaction, 1 = Fraudulent transaction).

Due to the highly imbalanced nature of the dataset, model evaluation focuses especially on identifying fraudulent transactions.

## Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Imbalanced-learn
- SHAP

## Project Workflow

### 1. Exploratory Data Analysis
- Dataset exploration and statistical analysis.
- Identification of missing values.
- Analysis of class distribution and data imbalance.

### 2. Data Preprocessing
- Log transformation of transaction amounts.
- Feature standardization using StandardScaler.
- Stratified train, validation, and test split.

### 3. Machine Learning Models

Three main classification algorithms are implemented and compared:

- **Logistic Regression:** Baseline classification model.
- **Random Forest:** Uses class weighting to handle imbalanced data.
- **XGBoost:** Uses class weighting through `scale_pos_weight`.

Additional experiments include:
- Random Undersampling.
- SMOTE (Synthetic Minority Over-sampling Technique).

### 4. Model Evaluation

Models are evaluated using:
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall Curve
- Confusion Matrix

Special attention is given to **Recall**, since detecting fraudulent transactions is a key objective of the project.

### 5. Hyperparameter Tuning and Threshold Optimization

GridSearchCV is used to optimize XGBoost hyperparameters, with Recall as the scoring metric.

The decision threshold is also adjusted to evaluate its impact on fraud detection performance.

### 6. Model Explainability

SHAP (SHapley Additive exPlanations) is used to understand how features influence model predictions.

Feature importance is also analyzed to identify the variables that contribute most to fraud detection.

### 7. Key Learnings

This project explores important concepts in Machine Learning, including:
  Working with highly imbalanced datasets.
  Data preprocessing and feature transformation.
  Classification algorithms and model comparison.
  Resampling techniques.
  Hyperparameter optimization.
  Classification threshold adjustment.
  Model evaluation and explainability using SHAP.
