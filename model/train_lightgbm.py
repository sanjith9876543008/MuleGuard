import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_curve

FIT_PATH = "data/external/train_fit.csv"
VALID_PATH = "data/external/valid.csv"

NUM_COLS = ["Amount Paid", "Amount Received"]
CAT_COLS = ["From Bank", "To Bank", "Payment Format",
            "Receiving Currency", "Payment Currency"]
USE_COLS = ["Timestamp"] + NUM_COLS + CAT_COLS + ["Is Laundering"]

print("Loading data...")
fit = pd.read_csv(FIT_PATH, usecols=USE_COLS)
valid = pd.read_csv(VALID_PATH, usecols=USE_COLS)

# Build features
for df in (fit, valid):
    df["hour"] = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M").dt.hour

# Make category columns consistent between fit and valid
categories = {}
for col in CAT_COLS:
    cats = fit[col].astype(str).unique()
    categories[col] = cats
    fit[col] = pd.Categorical(fit[col].astype(str), categories=cats)
    valid[col] = pd.Categorical(valid[col].astype(str), categories=cats)

FEATURES = NUM_COLS + CAT_COLS + ["hour"]
X_fit, y_fit = fit[FEATURES], fit["Is Laundering"]
X_valid, y_valid = valid[FEATURES], valid["Is Laundering"]

print("Training LightGBM...")
start = time.time()
model = lgb.LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_fit, y_fit)
train_time = time.time() - start

print("Scoring validation set...")
scores = model.predict_proba(X_valid)[:, 1]

pr_auc = average_precision_score(y_valid, scores)
fpr, tpr, _ = roc_curve(y_valid, scores)

def recall_at_fpr(target):
    ok = fpr <= target
    return tpr[ok].max() if ok.any() else 0.0

n_normal = int((y_valid == 0).sum())
n_susp = int((y_valid == 1).sum())

print("\n===== LightGBM results on validation =====")
print(f"Training time        : {train_time:.1f} seconds")
print(f"PR-AUC               : {pr_auc:.4f}")
for target in (0.001, 0.01):
    r = recall_at_fpr(target)
    print(f"Recall at FPR {target*100:.1f}%  : {r*100:.2f}%  "
          f"(~{int(target*n_normal):,} false alarms, "
          f"catches ~{int(r*n_susp)} of {n_susp})")

joblib.dump({"model": model, "features": FEATURES, "categories": categories},
            "model/lgbm_model.pkl")
print("\nSaved model/lgbm_model.pkl")
