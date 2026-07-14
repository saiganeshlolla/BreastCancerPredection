import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load cleaned dataset
df = pd.read_csv("data/cleaned_metabric.csv")

# Convert target variable
target_encoder = LabelEncoder()
df["Overall Survival Status"] = target_encoder.fit_transform(df["Overall Survival Status"])

# Convert all categorical columns
label_encoders = {}

for column in df.select_dtypes(include=["object"]).columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])
    label_encoders[column] = encoder

# Features and Target
X = df.drop("Overall Survival Status", axis=1)
y = df["Overall Survival Status"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Samples :", X_train.shape)
print("Testing Samples  :", X_test.shape)

# Save processed datasets
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("Feature Engineering Completed Successfully!")