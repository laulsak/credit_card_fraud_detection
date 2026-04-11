# Credit Card Fraud Detection

A machine learning baseline project for credit card fraud detection on a highly imbalanced dataset.

The project focuses on building a solid baseline pipeline and evaluating models with metrics that are more meaningful than accuracy alone.

## Project Goal

The aim of this project is to detect fraudulent credit card transactions using supervised machine learning.

Because fraud datasets are highly imbalanced, the project emphasizes:
-precision
-recall
-F1-score
-precision-recall AUC
-threshold tuning

instead of just relying on accuracy alone.

## Dataset

the dataset contains:
-PCA features `V1`-`V8``
-`Time``
-`Amount``
-target variable `Class``

Target:
-`0`= non-fraud
-`1`= fraud

## Project Structure

```text
credit-card-fraud-detection/
├── data/
│   └── creditcard.csv
├── notebooks/
├── outputs/
│   └── pr_curve.png
├── src/
│   ├── eda_and_dataloader.py
│   ├── dummy_baseline.py
│   ├── train_logreg.py
│   ├── threshold_tuning.py
│   └── pr_curve.py
├── .gitignore
├── README.md
└── requirements.txt

```md
## What Has Been Done

### 1. Exploratory Data Analysis
Initial inspection of dataset shape, class balance, and basic summary statistics.

### 2. Dummy Baseline
A naive baseline that predicts every transaction as non-fraud.

### 3. Logistic Regression Baseline

### 4. Threshold Tuning
Manual threshold comparison to study the trade-off between precision and recall

### 5. Precision-Recall Curve
A PR curve to evaluate performance in the imbalanced classification setting.

## Model Comparison

| Model | Precision | Recall | F1-score | PR AUC |
|------|-----------|--------|----------|--------|
| Logistic Regression | 0.060976 | 0.918367 | 0.114358 | 0.715912 |
| Random Forest | 0.948718 | 0.755102 | 0.840909 | 0.862112 |

The Random Forest model substantially improved precision and overall PR AUC compared to logistic regression, while logistic regression achieved higher recall. This highlights the trade-off between catching as many fraud cases as possible and minimizing false alarms.


## PR Curve Comparison

Below is a comparison of the precision-recall curves for the two baseline models:

![PR Curve Comparison](outputs/pr_curve_comparison.png)

## Key Findings

- Accuracy alone is misleading for highly imbalanced fraud detection.
- Balanced logistic regression achieved very high recall, but at the cost of many false positives.
- Random Forest produced much higher precision and a better overall PR AUC.
- Threshold tuning was essential for understanding the trade-off between fraud recall and operational false alarms.
