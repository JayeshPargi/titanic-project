# Titanic Survival Prediction

An end-to-end machine learning classification pipeline that predicts passenger survival on the Titanic using structured data preprocessing, feature engineering, and multiple classification algorithms.

## Overview

This project walks through a complete ML workflow — from raw data to model comparison — using the classic Titanic dataset. It covers exploratory data analysis, feature engineering, handling missing values, encoding categorical variables, and training/evaluating three different classifiers.

## Tech Stack

- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn

## What It Does

1. **Data Inspection & EDA** — Reviews dataset structure, missing values, and statistical summaries; visualizes survival distribution, age distribution, and feature correlations.
2. **Feature Engineering** — Creates a `FamilySize` feature from `SibSp` and `Parch`, and extracts passenger `Title` from the `Name` column using RegEx.
3. **Data Cleaning** — Drops irrelevant columns (`PassengerId`, `Name`, `Ticket`, `Cabin`), imputes missing numerical values with the mean and categorical values with the mode, and label-encodes categorical features.
4. **Model Training** — Trains and evaluates three classifiers:
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Decision Tree (tuned via `GridSearchCV` with 5-fold cross-validation)
5. **Feature Importance** — Uses a Random Forest classifier to rank feature importance, identifying `Sex` and `Fare` as the strongest predictors of survival.
6. **Model Evaluation** — Compares all models using accuracy, confusion matrices, and classification reports (precision, recall, F1-score).

## Results

| Model | Accuracy |
|---|---|
| Logistic Regression | ~80% |
| Decision Tree (tuned) | Best params via GridSearchCV |
| Average Cross-Validation Score | ~79.6% |

## How to Run

1. Clone this repository
2. Install dependencies:
```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
```
3. Place `titanic.csv` in the project directory
4. Run the script:
```bash
   python ml.py
```

## Key Learnings

- Feature engineering (family size, title extraction) meaningfully improves model signal over raw columns.
- Gender and fare were the strongest predictors of survival probability.
- Hyperparameter tuning via GridSearchCV helped prevent overfitting on the Decision Tree model.
