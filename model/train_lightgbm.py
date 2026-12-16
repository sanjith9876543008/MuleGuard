import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_curve

DATA_PATH = "data/external/li_medium.csv"
FEAT1_PATH = "data/external/account_features.npy"
FEAT2_PATH = "data/external/account_features2.npy"
FEAT3_PATH = "data/external/account_features3.npy"

TRAIN_CUTOFF = "2022/09/14 05:39"   # before this = training period
VALID_CUTOFF = "2022/09/12 05:39"   # last 2 days of training = validation
NORMAL_FRACTION = 0.04              # downsample normals in the fit part only
CHUNK_SIZE = 1_000_000

COLS = ["Timestamp", "Amount Paid", "Amount Received", "Receiving Currency",
        "Payment Currency", "Payment Format", "Is Laundering"]
NUM_COLS = ["Amount Paid", "Amount Received"]
CAT_COLS = ["Payment Format", "Receiving Currency", "Payment Currency"]
HIST_COLS = [
    # from account_features.npy (5 columns)
    "sender_out", "sender_in", "receiver_in", "receiver_out",
    "hours_since_sender_received",
    # from account_features2.npy (9 columns)
    "receiver_unique_senders", "sender_unique_receivers",
    "sender_total_out", "receiver_total_in",
    "amount_vs_sender_avg", "amount_vs_receiver_avg",
    "hours_since_sender_sent", "hours_since_receiver_received",
    "pair_prior_count",
    # from account_features3.npy (8 columns)
    "reverse_prior_count", "sender_txn_24h", "receiver_in_24h",
    "sender_txn_1h", "receiver_in_1h", "receiver_total_out",
    "receiver_out_24h", "receiver_out_in_ratio",
]

feats1 = np.load(FEAT1_PATH, mmap_mode="r")
feats2 = np.load(FEAT2_PATH, mmap_mode="r")
feats3 = np.load(FEAT3_PATH, mmap_mode="r")
assert feats1.shape[1] == 5, "account_features.npy should have 5 columns"
assert feats2.shape[1] == 9, "account_features2.npy should have 9 columns"
assert feats3.shape[1] == 8, "account_features3.npy should have 8 columns"
assert len(feats1) == len(feats2) == len(feats3)
rng = np.random.default_rng(42)

fit_parts, valid_parts = [], []
n_train_rows = 0
offset = 0
t0 = time.time()

print("Reading data and attaching features...")
for i, chunk in enumerate(pd.read_csv(DATA_PATH, usecols=COLS,
                                      chunksize=CHUNK_SIZE)):
    n = len(chunk)
    hist = pd.DataFrame(
        np.hstack([np.asarray(feats1[offset:offset + n]),
                   np.asarray(feats2[offset:offset + n]),
                   np.asarray(feats3[offset:offset + n])]),
        columns=HIST_COLS, index=chunk.index)
    offset += n
    chunk = pd.concat([chunk, hist], axis=1)

    is_train = chunk["Timestamp"] < TRAIN_CUTOFF
    is_valid = is_train & (chunk["Timestamp"] >= VALID_CUTOFF)
    is_fit = is_train & ~is_valid
    n_train_rows += int(is_train.sum())

    fit = chunk[is_fit]
    keep = (fit["Is Laundering"] == 1) | (rng.random(len(fit)) < NORMAL_FRACTION)
    fit_parts.append(fit[keep])
    valid_parts.append(chunk[is_valid])

    if (i + 1) % 5 == 0:
        print(f"  {offset:,} rows read | {(time.time() - t0) / 60:.1f} min")

assert offset == len(feats1), "Row count does not match the feature files!"

fit = pd.concat(fit_parts, ignore_index=True)
valid = pd.concat(valid_parts, ignore_index=True)
del fit_parts, valid_parts

print("\nSplit check (valid should be normal 3,783,344 | suspicious 2,003):")
print(f"  Training-period rows : {n_train_rows:,}   (expected 25,002,371)")
print(f"  Fit   -> normal {(fit['Is Laundering'] == 0).sum():,} | "
      f"suspicious {(fit['Is Laundering'] == 1).sum():,}")
print(f"  Valid -> normal {(valid['Is Laundering'] == 0).sum():,} | "
      f"suspicious {(valid['Is Laundering'] == 1).sum():,}")

# ---- Features ----
for df in (fit, valid):
    df["hour"] = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M").dt.hour

categories = {}
for col in CAT_COLS:
    cats = fit[col].astype(str).unique()
    categories[col] = cats
    fit[col] = pd.Categorical(fit[col].astype(str), categories=cats)
    valid[col] = pd.Categorical(valid[col].astype(str), categories=cats)

FEATURES = NUM_COLS + CAT_COLS + ["hour"] + HIST_COLS
X_fit, y_fit = fit[FEATURES], fit["Is Laundering"]
X_valid, y_valid = valid[FEATURES], valid["Is Laundering"]

print("\nTraining LightGBM v4 (22 account-history features)...")
start = time.time()
model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                           num_leaves=63, random_state=42, n_jobs=-1)
model.fit(X_fit, y_fit)
train_time = time.time() - start

scores = model.predict_proba(X_valid)[:, 1]
pr_auc = average_precision_score(y_valid, scores)
fpr, tpr, _ = roc_curve(y_valid, scores)


def recall_at_fpr(target):
    ok = fpr <= target
    return tpr[ok].max() if ok.any() else 0.0


n_normal = int((y_valid == 0).sum())
n_susp = int((y_valid == 1).sum())

print("\n===== LightGBM v4 on validation =====")
print("(v3 was: PR-AUC 0.1718 | recall 28.26% at 0.1% FPR | 65.55% at 1% FPR)")
print(f"Training time        : {train_time:.1f} seconds")
print(f"PR-AUC               : {pr_auc:.4f}")
for target in (0.001, 0.01):
    r = recall_at_fpr(target)
    print(f"Recall at FPR {target * 100:.1f}%  : {r * 100:.2f}%  "
          f"(~{int(target * n_normal):,} false alarms, "
          f"catches ~{int(r * n_susp)} of {n_susp})")

print("\nFeature importance (how often each feature was used):")
imp = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
for name, val in imp:
    print(f"  {name:30s} {val}")

joblib.dump({"model": model, "features": FEATURES, "categories": categories},
            "model/lgbm_v4.pkl")
print("\nSaved model/lgbm_v4.pkl")