import pandas as pd

df = pd.read_csv("data/cleaned_metabric.csv")

print("Total Columns:", len(df.columns))

print("\nColumns:")
for col in df.columns:
    print(col)