import pandas as pd

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/Breast Cancer METABRIC.csv")

print("Original Shape:", df.shape)

# -----------------------------
# Remove rows where target is missing
# -----------------------------
df = df.dropna(subset=["Overall Survival Status"])

print("After Removing Missing Target:", df.shape)

# -----------------------------
# Remove unnecessary columns
# -----------------------------
drop_columns = [
    "Patient ID",
    "Overall Survival (Months)",
    "Patient's Vital Status",
    "Relapse Free Status",
    "Relapse Free Status (Months)"
]

df = df.drop(columns=drop_columns)

print("After Removing Unnecessary Columns:", df.shape)

print("After Removing Unnecessary Columns:", df.shape)

# -----------------------------
# Fill Numerical Missing Values
# -----------------------------
numerical_columns = df.select_dtypes(include=["float64", "int64"]).columns

for col in numerical_columns:
    df[col] = df[col].fillna(df[col].median())

# -----------------------------
# Fill Categorical Missing Values
# -----------------------------
categorical_columns = df.select_dtypes(include=["object"]).columns

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# -----------------------------
# Check Missing Values
# -----------------------------
print("\nRemaining Missing Values")
print(df.isnull().sum())

# -----------------------------
# Save Clean Dataset
# -----------------------------
df.to_csv("data/cleaned_metabric.csv", index=False)

print("\nDataset cleaned successfully.")
print("Clean Dataset Shape:", df.shape)