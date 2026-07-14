import pandas as pd

X_train = pd.read_csv("data/X_train.csv")

print("Number of Features:", X_train.shape[1])

print("\nFeature Names:")
for col in X_train.columns:
    print(col)