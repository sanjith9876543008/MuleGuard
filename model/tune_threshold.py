
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_curve

print("Loading training sample...")

df = pd.read_csv("data/external/train_sample.csv")

df["Hour"] = pd.to_datetime(
    df["Timestamp"], format="%Y/%m/%d %H:%M"
).dt.hour

features = [
    "Amount Paid", "Amount Received",
    "From Bank", "To Bank", "Hour",
    "Payment Format", "Receiving Currency",
    "Payment Currency"
]

X = df[features]
y = df["Is Laundering"].astype(int)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

numeric = ["Amount Paid", "Amount Received", "Hour"]
categorical = [
    "From Bank", "To Bank", "Payment Format",
    "Receiving Currency", "Payment Currency"
]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=500,
        random_state=42
    ))
])

print("Training fresh model...")
model.fit(X_train, y_train)

print("Checking validation probabilities...")
probabilities = model.predict_proba(X_val)[:, 1]

fpr, tpr, thresholds = roc_curve(y_val, probabilities)

target_fpr = 0.001
valid = np.where(fpr <= target_fpr)[0]

best = valid[np.argmax(tpr[valid])]
threshold = thresholds[best]

predictions = (probabilities >= threshold).astype(int)

print("\n===== THRESHOLD RESULTS =====")
print("Chosen threshold:", threshold)
print("Validation false-positive rate:", fpr[best])
print("Validation recall:", tpr[best])

print("\n===== VALIDATION CONFUSION MATRIX =====")
print(confusion_matrix(y_val, predictions))

print("\n===== VALIDATION REPORT =====")
print(classification_report(
    y_val, predictions,
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

joblib.dump(
    {"model": model, "threshold": threshold},
    "model/logistic_tuned.pkl"
)

print("\nSaved: model/logistic_tuned.pkl")
