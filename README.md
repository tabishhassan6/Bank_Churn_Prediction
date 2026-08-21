# Bank Customer Churn Prediction using Machine Learning

## Project Overview

This project focuses on predicting whether a bank customer is likely to churn (leave the bank) using Machine Learning classification algorithms.

The goal is to analyze customer and account-related information and build models that can identify customers who are at risk of leaving.

## Objective

To develop and evaluate machine learning models for predicting customer churn and identify patterns that can help banks take proactive customer-retention measures.

## Dataset

The project uses the **Churn_Modelling.csv** dataset.

The target variable is:

- `0` → Customer retained
- `1` → Customer churned

Some of the features include:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Has Credit Card
- Is Active Member
- Estimated Salary

## Data Preprocessing

The following preprocessing steps were performed:

- Removed unnecessary columns:
  - `RowNumber`
  - `CustomerId`
  - `Surname`
- Checked the dataset structure and class distribution.
- Converted categorical variables using **One-Hot Encoding**.
- Split the dataset into training and testing sets using an 80/20 split.
- Applied **StandardScaler** for feature scaling.
- Handled class imbalance using **SMOTE** and class-weighted learning.

## Models Implemented

Two classification algorithms were implemented and evaluated:

1. **Logistic Regression**
2. **Random Forest Classifier**

Both models were configured to handle class imbalance using class weights.

## Model Evaluation

The models were evaluated using:

- Confusion Matrix
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- 5-Fold Cross-Validation

Different probability thresholds were also tested to analyze their effect on classification performance.

## Project Workflow

1. Data Loading
2. Data Exploration
3. Data Cleaning
4. Categorical Encoding
5. Train-Test Split
6. Class Imbalance Handling
7. Feature Scaling
8. Model Training
9. Model Evaluation
10. Cross-Validation

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook

## Results

The implemented models were evaluated using multiple classification metrics, including F1-score and ROC-AUC, to assess their ability to identify customers at risk of churn.

## Future Improvements

- Hyperparameter tuning
- Feature importance analysis
- Model comparison with additional algorithms
- Deployment as a web application
- Building an interactive churn prediction interface

## Author
Tashifa Hassan
