import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score, confusion_matrix, classification_report)


def main():
    df = pd.read_csv("data/creditcard.csv")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = 0.2, stratify=y, random_state=42
    )

    #Preprocessing for "Time" and "Amount" columns

    numeric_to_scale = ["Time", "Amount"]
    remaining_cols = [col for col in X.columns if col not in numeric_to_scale]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "scaled_num", Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_to_scale,
            ),
            ("passthrough_rest", "passthrough", remaining_cols),
        ]
    )


    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    # Fit the model
    model.fit(X_train, y_train)

    #Let's make the predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    #Evaluations
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print("=== Logistic Regression Baseline ===")
    print(f"Precision: {precision:.6f}")
    print(f"Recall:     {recall:.6f}")
    print(f"F1-score:   {f1:.6f}")
    print(f"PR AUC:     {pr_auc:.6f}")

    print("\n=== Confusion Matrix ===")
    print(cm)

    print("\n=== Classification Report ===")
    print(report)

if __name__ == "__main__":
    main()










