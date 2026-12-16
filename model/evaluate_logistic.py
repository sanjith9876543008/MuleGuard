import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

print("Loading model...")
model = joblib.load("model/logistic_model.pkl")

print("Loading test data...")
df = pd.read_csv("data/external/test.csv")

df["Hour"] = pd.to_datetime(
    df["Timestamp"], format="%Y/%m/%d %H:%M"
).dt.hour

features = [
    "Amount Paid",
    "Amount Received",
    "From Bank",
    "To Bank",
    "Hour",
    "Payment Format",
    "Receiving Currency",
    "Payment Currency"
]

X = df[features]
y = df["Is Laundering"].astype(int)

print("Making predictions...")
predictions = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y, predictions))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y, predictions,
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

print("PR-AUC:", average_precision_score(y, probabilities))