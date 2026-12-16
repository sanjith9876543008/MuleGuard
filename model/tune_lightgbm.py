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

TRAIN_CUTOFF = "2022/09/14 05:39"
VALID_CUTOFF = "2022/09/12 05:39"
NORMAL_FRACTION = 0.12
CHUNK_SIZE = 1_000_000

COLS = ["Timestamp", "Amount Paid", "Amount Received", "Receiving Currency",
        "Payment Currency", "Payment Format", "Is Laundering"]
NUM_COLS = ["Amount Paid", "Amount Received"]
CAT_COLS = ["Payment Format", "Receiving Currency", "Payment Currency"]
HIST_COLS = [
    "sender_out", "sender_in", "receiver_in", "receiver_out",
    "hours_since_sender_received",
    "receiver_unique_senders", "sender_unique_receivers",
    "sender_total_out", "receiver_total_in",
    "amount_vs_sender_avg", "amount_vs_receiver_avg",
    "hours_since_sender_sent", "hours_since_receiver_received",
    "pair_prior_count",
    "reverse_prior_count", "sender_txn_24h", "receiver_in_24h",
    "sender_txn_1h", "receiver_in_1h", "receiver_total_out",
    "receiver_out_24h", "receiver_out_in_ratio",
]

# ---- The settings we want to try (name, changes from default) ----
CONFIGS = [
    ("A_lr05_l63",  dict(learning_rate=0.05, num_leaves=63,  min_child_samples=20)),
    ("B_lr02_l63",  dict(learning_rate=0.02, num_leaves=63,  min_child_samples=20)),
    ("C_lr03_l31",  dict(learning_rate=0.03, num_leaves=31,  min_child_samples=50)),
    ("D_lr03_l127", dict(learning_rate=0.03, num_leaves=127, min_child_samples=50)),
    ("E_regular",   dict(learning_rate=0.03, num_leaves=63,  min_child_samples=100,
                         reg_lambda=5.0, colsample_bytree=0.7,
                         subsample=0.8, subsample_freq=1)),
    ("F_spw5",      dict(learning_rate=0.03, num_leaves=31,  min_child_samples=50,
                         scale_pos_weight=5.0)),
]

# ---- Load data (same as v4) ----
feats1 = np.load(FEAT1_PATH, mmap_mode="r")
feats2 = np.load(FEAT2_PATH, mmap_mode="r")
feats3 = np.load(FEAT3_PATH, mmap_mode="r")
assert feats1.shape[1] == 5 and feats2.shape[1] == 9 and feats3.shape[1] == 8
assert len(feats1) == len(feats2) == len(feats3)
rng = np.random.default_rng(42)

fit_parts, valid_parts = [], []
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

print(f"\nFit   -> normal {(fit['Is Laundering'] == 0).sum():,} | "
      f"suspicious {(fit['Is Laundering'] == 1).sum():,}")
print(f"Valid -> normal {(valid['Is Laundering'] == 0).sum():,} | "
      f"suspicious {(valid['Is Laundering'] == 1).sum():,}")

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
n_normal = int((y_valid == 0).sum())
n_susp = int((y_valid == 1).sum())


def recall_at_fpr(fpr, tpr, target):
    ok = fpr <= target
    return tpr[ok].max() if ok.any() else 0.0


# ---- Try each setting ----
results = []
best_model, best_name, best_pr = None, None, -1.0

for name, params in CONFIGS:
    print(f"\nTraining {name} ...")
    start = time.time()
    model = lgb.LGBMClassifier(
        n_estimators=3000, metric="average_precision",
        random_state=42, n_jobs=-1, verbose=-1, **params)
    model.fit(
        X_fit, y_fit, eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False),
                   lgb.log_evaluation(0)])
    secs = time.time() - start

    scores = model.predict_proba(X_valid)[:, 1]
    pr_auc = average_precision_score(y_valid, scores)
    fpr, tpr, _ = roc_curve(y_valid, scores)
    r01 = recall_at_fpr(fpr, tpr, 0.001)
    r1 = recall_at_fpr(fpr, tpr, 0.01)

    results.append((name, model.best_iteration_, pr_auc, r01, r1, secs))
    print(f"  trees {model.best_iteration_} | PR-AUC {pr_auc:.4f} | "
          f"recall 0.1% FPR {r01 * 100:.2f}% | 1% FPR {r1 * 100:.2f}% | "
          f"{secs:.0f}s")

    if pr_auc > best_pr:
        best_pr, best_name, best_model = pr_auc, name, model

# ---- Comparison table ----
print("\n===== Comparison on validation =====")
print(f"{'setting':14s} {'trees':>6s} {'PR-AUC':>8s} {'rec@0.1%':>9s} {'rec@1%':>8s}")
print(f"{'v3 (old)':14s} {'':>6s} {0.1718:8.4f} {28.26:8.2f}% {65.55:7.2f}%")
print(f"{'v4 (old)':14s} {300:6d} {0.1653:8.4f} {28.11:8.2f}% {66.80:7.2f}%")
for name, trees, pr, r01, r1, secs in results:
    print(f"{name:14s} {trees:6d} {pr:8.4f} {r01 * 100:8.2f}% {r1 * 100:7.2f}%")

print(f"\nBest by PR-AUC: {best_name} ({best_pr:.4f})")
print(f"Out of {n_susp} suspicious: recall numbers above are on validation, "
      f"not final test scores.")

joblib.dump({"model": best_model, "features": FEATURES, "categories": categories,
             "setting": best_name}, "model/lgbm_v5.pkl")
print("Saved model/lgbm_v5.pkl")