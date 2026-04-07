import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("data/creditcard.csv")

y = df["Class"]

y_pred = [0] * len(y)

print("Accuracy", accuracy_score(y, y_pred))
print("Precision", precision_score(y, y_pred, zero_division=0))
print("Recall:", recall_score(y, y_pred, zero_division=0))
print("F1:", f1_score(y, y_pred, zero_division=0))

print("\nConfusion matrix:")
print(confusion_matrix(y, y_pred))