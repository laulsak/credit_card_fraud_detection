import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


def main():
    df = pd.read_csv("data/creditcard.csv")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    numeric_to_scale = ["Time", "Amount"]
    remaining_cols = [col for col in X.columns if col not in numeric_to_scale]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "scaled_num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_to_scale,
            ),
            (
            "passthrough_rest", "passthrough", remaining_cols,
            ),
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

    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]

    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    print("threshold | precision | recall | f1")
    print("-----------------------------------")

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print(f"{threshold:8.1f} | {precision:9.6f} | {recall:6.6f} | {f1:6.6f}")

    chosen_threshold = 0.8
    y_pred_chosen = (y_proba >= chosen_threshold).astype(int)

    print(f"\n=== Confusion Matrix at threshold {chosen_threshold} ===")
    print(confusion_matrix(y_test, y_pred_chosen))

if __name__ == "__main__":
    main()






