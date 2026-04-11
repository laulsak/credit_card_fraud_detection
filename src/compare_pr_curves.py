import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score


def build_preprocessor(X):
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
                "passthrough_rest",
                "passthrough",
                remaining_cols,
            ),
        ]
    )
    return preprocessor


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

    # Logistic Regression pipeline
    logreg_model = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X)),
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

    # Random Forest pipeline
    rf_model = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    logreg_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    y_proba_logreg = logreg_model.predict_proba(X_test)[:, 1]
    y_proba_rf = rf_model.predict_proba(X_test)[:, 1]

    precision_logreg, recall_logreg, _ = precision_recall_curve(y_test, y_proba_logreg)
    precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_proba_rf)

    ap_logreg = average_precision_score(y_test, y_proba_logreg)
    ap_rf = average_precision_score(y_test, y_proba_rf)

    print(f"Logistic Regression AP: {ap_logreg:.6f}")
    print(f"Random Forest AP:       {ap_rf:.6f}")

    plt.figure(figsize=(8, 6))
    plt.plot(
        recall_logreg,
        precision_logreg,
        linewidth=2,
        label=f"Logistic Regression (AP = {ap_logreg:.4f})",
    )
    plt.plot(
        recall_rf,
        precision_rf,
        linewidth=2,
        label=f"Random Forest (AP = {ap_rf:.4f})",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.grid(True)
    plt.legend()

    plt.savefig("outputs/pr_curve_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()