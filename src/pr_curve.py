import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, average_precision_score


def main():
    # Loading the data
    df = pd.read_csv("data/creditcard.csv")

    # Splitting features and target
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # Preprocessing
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

    # Model pipeline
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

    # Fitting the model
    model.fit(X_train, y_train)

    # Fraud probabilities
    y_proba = model.predict_proba(X_test)[:, 1]

    # PR curve values
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print(f"Average Precision / PR AUC: {pr_auc:.6f}")
    print(f"Number of threshold points: {len(thresholds)}")

    # Plotting PR curve
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (AP = {pr_auc:.4f})")
    plt.grid(True)

    # Saving the figure
    plt.savefig("outputs/pr_curve.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()

