import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("data/cleaned_metabric.csv")

print("Dataset Shape:", df.shape)

# -----------------------------
# Target Distribution
# -----------------------------
target_counts = df["Overall Survival Status"].value_counts()

print("\nTarget Distribution:")
print(target_counts)

plt.figure(figsize=(6,4))
target_counts.plot(kind="bar")
plt.title("Overall Survival Status")
plt.xlabel("Status")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.show()

# -----------------------------
# Age Distribution
# -----------------------------
plt.figure(figsize=(8,5))
plt.hist(df["Age at Diagnosis"], bins=20)
plt.title("Age at Diagnosis")
plt.xlabel("Age")
plt.ylabel("Patients")
plt.tight_layout()
plt.show()

# -----------------------------
# Tumor Size Distribution
# -----------------------------
plt.figure(figsize=(8,5))
plt.hist(df["Tumor Size"], bins=20)
plt.title("Tumor Size")
plt.xlabel("Tumor Size")
plt.ylabel("Patients")
plt.tight_layout()
plt.show()

# -----------------------------
# Tumor Stage Distribution
# -----------------------------
plt.figure(figsize=(6,4))
df["Tumor Stage"].value_counts().sort_index().plot(kind="bar")
plt.title("Tumor Stage")
plt.xlabel("Stage")
plt.ylabel("Patients")
plt.tight_layout()
plt.show()