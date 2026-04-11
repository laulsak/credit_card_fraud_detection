# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions on a highly imbalanced dataset.

The goal of this project is to build a fraud detection pipeline and evaluate models using metrics that are more informative than accuracy alone. The project focuses on practical model comparison, threshold tuning, and precision-recall analysis for imbalanced classification.

## Project Goal

The aim of this project is to detect fraudulent credit card transactions using supervised machine learning.

Because fraud detection is a highly imbalanced classification problem, the project focuses on: 

- precision
- recall
- F1-score
- precision-recall AUC
- threshold tuning

rather than relying on accuracy alone.


## Dataset

the dataset contains anonymized PCA-transformed features (`V1`-`V28`), along with:

- `Time``
- `Amount``
- target variable `Class``

Target values:
- `0`= non-fraud
- `1`= fraud

the dataset itself is highly imbalanced, which makes fraud detection a good use case for precision-recall based eval.

## Project Structure

```text
credit_card_fraud_detection/
├── data/
│   └── creditcard.csv
├── notebooks/
├── outputs/
│   ├── pr_curve.png
│   └── pr_curve_comparison.png
├── src/
│   ├── eda_and_dataloader.py
│   ├── dummy_baseline.py
│   ├── train_logreg.py
│   ├── train_random_forest.py
│   ├── threshold_tuning.py
│   ├── pr_curve.py
│   └── compare_pr_curves.py
├── .gitignore
├── README.md
└── requirements.txt
```


## What Has Been Done

### 1. Exploratory Data Analysis
Initial inspection of dataset shape, class balance, fraud percentage and summary statistics for variables such as transaction amount.

### 2. Dummy Baseline
A naive baseline that predicts every transaction as non-fraud. This shows why accuracy alone is misleading in an imbalanced fraud detection problem.

### 3. Logistic Regression Baseline
A logistic regression pipeline was trained using preprocessing for `Time`and `Amount`, with `class_weight="balanced"`to better account for the minority fraud class.

### 4. Random Forest Baseline
A random forest model was trained using the same train/test split and preprocessing pipeline in order to compare logistic regression method to a tree-based one.

### 5. Threshold Tuning
Manual threshold tuning was used to examine the trade-off between precision and recall for the logistic regression model. This helps to illustrate how fraud detection performance changes depending on the decision threshold.

### 6. Precision-Recall Curve
Precision-recall curves were plotted to evaluate model performance in the imbalanced classification setting. A comparison plot was created for logistic regression and random forest.

## Models and Preprocessing

the project uses scikit-learn pipelines and column-based preprocessing.

### Preprocessing
- `Time`and `Amount` are imputed and standardized
-Remaining PCA-transformed features are passed through unchanged

### Models
- Logistic Regression with `class_weight="balanced"``
- Random Forest with `class_weight="balanced"`

## Results

## Model Comparison

| Model | Precision | Recall | F1-score | PR AUC |
|------|-----------|--------|----------|--------|
| Logistic Regression | 0.060976 | 0.918367 | 0.114358 | 0.715912 |
| Random Forest | 0.948718 | 0.755102 | 0.840909 | 0.862112 |

The Random Forest model substantially improved precision and overall precision-recall AUC compared to logistic regression, while logistic regression achieved higher recall. This shows the trade-off between catching as many fraud cases as possible and minimizing false alarms.


## PR Curve Comparison

Below is a comparison of the precision-recall curves for the two baseline models:

![PR Curve Comparison](outputs/pr_curve_comparison.png)

## Key Findings

- Accuracy alone is misleading for highly imbalanced fraud detection.
- Balanced logistic regression achieved very high recall, but at the cost of many false positives.
- Random Forest produced much higher precision and a better overall PR AUC.
- Threshold tuning was essential for understanding the trade-off between fraud recall and operational false alarms.

## How to Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run exploratory data analysis
```bash
python src/eda_and_dataloader.py
```

### Run the dummy baseline
```bash
python src/dummy_baseline.py
```
 
### Train and evaluate logistic regression
```bash
python src/train_logreg.py
```

### Train and evaluate random forest
```bash
python src/train_random_forest.py
```

### Run threshold tuning
```bash
python src/threshold_tuning.py
```

### Generate the logistic regression PR curve
```bash
python src/pr_curve.py
```

### Generate the model comparison PR curve
```bash
python src/compare_pr_curves.py
```

## Tech Stack

- Python
- pandas
- scikit-learn
- matplotlib


## Future improvements

Possible next steps for the project to include:

- cross-validation for more robust model comparison
- additional threshold selection strategies based on business costs
- feature importance analysis for the random forest model
- ROC-AUC comparison alongside PR-based metrics
- trying gradient boosting models such as XGBoost or LightGBM
- packaging the project into a more reusable training and evaluation workflow


