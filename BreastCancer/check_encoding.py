import pandas as pd

X_train = pd.read_csv("data/X_train.csv")

print(X_train.head())

print("\nData Types:")
print(X_train.dtypes)