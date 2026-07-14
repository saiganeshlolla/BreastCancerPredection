import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv").values.ravel()

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, "models/random_forest.pkl")

print("Model saved successfully!")
