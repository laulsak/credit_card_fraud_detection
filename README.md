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