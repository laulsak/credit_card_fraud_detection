import pandas as pd

df = pd.read_csv("data/creditcard.csv")
print(df.head())
df.info()
print(df.describe())

print("\nClass counts:")
print(df["Class"].value_counts())

print("\nClass proportions:")
print(df["Class"].value_counts(normalize=True))

print("\nFraud percentage:")
print(df["Class"].mean() * 100)

print("\nAmount summary:")
print(df["Amount"].describe())

