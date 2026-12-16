import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

print("Loading training sample...")

df = pd.read_csv("data/external/train_sample.csv")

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

X = df[features].copy()
y = df["Is Laundering"].astype(int)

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

print("Training Logistic Regression...")

model.fit(X, y)

joblib.dump(model, "model/logistic_model.pkl")

print("\n===== MODEL TRAINED =====")
print("Training transactions:", len(df))
print("Suspicious transactions:", int(y.sum()))
print("Normal transactions:", int((y == 0).sum()))
print("Saved: model/logistic_model.pkl")
