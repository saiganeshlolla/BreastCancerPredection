import pandas as pd

# Load the dataset
df = pd.read_csv("data/Breast Cancer METABRIC.csv")

# Display basic information
print("=" * 60)
print("Dataset Shape")
print(df.shape)

print("\n" + "=" * 60)
print("First 5 Rows")
print(df.head())

print("\n" + "=" * 60)
print("Column Names")
print(df.columns.tolist())

print("\n" + "=" * 60)
print("Data Types")
print(df.dtypes)

print("\n" + "=" * 60)
print("Missing Values")
print(df.isnull().sum())

print("\n" + "=" * 60)
print("Duplicate Rows")
print(df.duplicated().sum())

print("\n" + "=" * 60)
print("Target Column Distribution")
print(df["Overall Survival Status"].value_counts())