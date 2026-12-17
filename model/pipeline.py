"""
MuleGuard pipeline: train and score mule-account detection on any transaction CSV.

  python mule_pipeline.py train --data data/external/li_medium.csv --model model/mule_model.pkl
  python mule_pipeline.py score --data new_transactions.csv --model model/mule_model.pkl --out-dir data/alerts

The CSV needs: Timestamp, two account columns (sender first, receiver second), Amount Paid,
Amount Received, Payment Currency, Receiving Currency, Payment Format. Training also needs
a label column (default "Is Laundering"). Every feature uses only transactions that happened
strictly before the one being scored, so nothing from the future leaks in.
"""
import argparse
import json
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve

CHUNK = 2_000_000
BLOCK = 1_000_000
EPOCH = pd.Timestamp("1970-01-01")
START = time.time()
COLS = dict(time="Timestamp", paid="Amount Paid", recv="Amount Received",
            pcur="Payment Currency", rcur="Receiving Currency", fmt="Payment Format")
PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=100,
              reg_lambda=5.0, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
              metric="average_precision", n_jobs=-1, verbose=-1)

PART = {
    "out_cnt": "payments sent so far", "in_cnt": "payments received so far",
    "out_amt": "total sent so far", "in_amt": "total received so far",
    "out_cnt_1h": "payments sent in the last hour", "in_cnt_1h": "payments received in the last hour",
    "out_cnt_24h": "payments sent in the last 24h", "in_cnt_24h": "payments received in the last 24h",
    "out_amt_24h": "amount sent in the last 24h", "in_amt_24h": "amount received in the last 24h",
    "hrs_since_out": "hours since last payment sent", "hrs_since_in": "hours since last payment received",
    "net_flow": "net flow so far", "fwd_ratio_24h": "payment vs money just received",
    "amt_vs_avg": "amount vs usual amount", "out_in_ratio": "sent/received ratio",
    "out_in_amt_24h": "sent/received ratio (24h)", "uniq_receivers": "different receivers paid so far",
    "uniq_senders": "different senders so far", "age_hours": "account age in the data (hours)",
}
EXTRA = {
    "pair_prior": "earlier payments between these two accounts",
    "reverse_prior": "earlier payments in the opposite direction",
    "amount_paid": "amount paid", "amount_received": "amount received",
    "same_currency": "same currency on both sides", "payment_format": "payment method",
    "paid_currency": "currency paid", "recv_currency": "currency received", "hour": "hour of day",
}


def log(msg):
    print(f"[{(time.time() - START) / 60:5.1f} min] {msg}", flush=True)


def pretty(name, v):
    if name[:2] in ("s_", "r_"):
        label = ("sender's " if name[0] == "s" else "receiver's ") + PART.get(name[2:], name[2:].replace("_", " "))
    else:
        label = EXTRA.get(name, name.replace("_", " "))
    if isinstance(v, str):
        return f"{label}: {v}"
    v = float(v)
    if np.isnan(v):
        return f"{label}: none yet"
    return f"{label}: {v:,.0f}" if abs(v) >= 100 else f"{label}: {v:,.2f}"


class Cats:
    """Maps text categories to integer codes; frozen when loaded from a trained model."""

    def __init__(self, names=None):
        self.names = list(names) if names is not None else []
        self.frozen = names is not None
        self.index = {n: i for i, n in enumerate(self.names)}

    def encode(self, values):
        codes, uniques = pd.factorize(values.astype(str))
        m = np.empty(len(uniques), dtype=np.int16)
        for j, u in enumerate(uniques):
            if u not in self.index and not self.frozen:
                self.index[u] = len(self.names)
                self.names.append(u)
            m[j] = self.index.get(u, -1)
        return m[codes]


def parse_time(s, fmt):
    try:
        return pd.to_datetime(s, format=fmt)
    except (ValueError, TypeError):
        return pd.to_datetime(s)


def num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0).to_numpy(np.float64)


def load_data(path, args, cats=None):
    header = list(pd.read_csv(path, nrows=0).columns)
    acct = [c for c in header if c.startswith("Account")]
    sender = args.sender_col or (acct[0] if len(acct) == 2 else None)
    receiver = args.receiver_col or (acct[1] if len(acct) == 2 else None)
    if sender is None or receiver is None:
        raise SystemExit(f"Could not find the two account columns. Header: {header}. "
                         "Use --sender-col and --receiver-col.")
    need = list(COLS.values()) + [sender, receiver]
    missing = [c for c in need if c not in header]
    if missing:
        raise SystemExit(f"Missing columns {missing}. Header: {header}")
    has_label = args.label_col in header
    use = need + ([args.label_col] if has_label else [])
    cats = cats or {k: Cats() for k in ("fmt", "pcur", "rcur")}
    log(f"Sender column: {sender} | receiver column: {receiver} | labels: {has_label}")

    P = {k: [] for k in ("sh", "rh", "tmin", "hour", "paid", "recv", "fmt", "pcur", "rcur", "y")}
    n = 0
    for chunk in pd.read_csv(path, usecols=use, chunksize=CHUNK):
        ts = parse_time(chunk[COLS["time"]], args.time_format)
        P["tmin"].append(((ts - EPOCH) // pd.Timedelta(minutes=1)).to_numpy(np.int64))
        P["hour"].append(ts.dt.hour.to_numpy(np.int8))
        P["sh"].append(pd.util.hash_pandas_object(chunk[sender].astype(str), index=False).to_numpy())
        P["rh"].append(pd.util.hash_pandas_object(chunk[receiver].astype(str), index=False).to_numpy())
        P["paid"].append(num(chunk[COLS["paid"]]))
        P["recv"].append(num(chunk[COLS["recv"]]))
        P["fmt"].append(cats["fmt"].encode(chunk[COLS["fmt"]]))
        P["pcur"].append(cats["pcur"].encode(chunk[COLS["pcur"]]))
        P["rcur"].append(cats["rcur"].encode(chunk[COLS["rcur"]]))
        if has_label:
            P["y"].append(chunk[args.label_col].to_numpy(np.int8))
        n += len(chunk)
        log(f"  read {n:,} rows")
    D = {k: np.concatenate(v) for k, v in P.items() if v}
    D["y"] = D.get("y")
    D["N"] = N = len(D["tmin"])
    D["T"] = (D["tmin"] - D["tmin"].min()).astype(np.int32)
    del D["tmin"]
    codes, uniq = pd.factorize(np.concatenate([D.pop("sh"), D.pop("rh")]))
    D["n_acc"] = len(uniq)
    D["S"], D["R"] = codes[:N], codes[N:]
    D.update(cats=cats, sender_col=sender, receiver_col=receiver, has_label=has_label)
    log(f"Loaded {N:,} transactions, {D['n_acc']:,} accounts")
    return D


def prepare(D, use_age):
    """Sorted event tables so any account's past can be looked up quickly."""
    T, S, R, n_acc = D["T"], D["S"], D["R"], D["n_acc"]
    shift = 1 << (int(T.max()) + 2).bit_length()
    D["SHIFT"], D["use_age"] = shift, use_age

    def table(keys, amt):
        order = np.argsort(keys)
        pref = np.zeros(len(keys) + 1)
        np.cumsum(amt[order], out=pref[1:])
        return keys[order], pref

    D["IN"] = table(R * shift + T, D["recv"])
    D["OUT"] = table(S * shift + T, D["paid"])
    assert n_acc < 3_000_000_000
    pair_code, uniq_raw = pd.factorize(S * n_acc + R)
    n_pairs = len(uniq_raw)
    D["pair_code"] = pair_code
    pk = pair_code * shift + T
    pk.sort()
    D["PAIR"] = pk
    pcs = pk // shift
    first = np.ones(len(pk), dtype=bool)
    first[1:] = pcs[1:] != pcs[:-1]
    fk = pk[first]
    fp, ft = fk // shift, fk % shift
    pair_s = np.empty(n_pairs, np.int64)
    pair_r = np.empty(n_pairs, np.int64)
    pair_s[pair_code] = S
    pair_r[pair_code] = R
    D["NEWREC"] = np.sort(pair_s[fp] * shift + ft)   # when each sender first paid each receiver
    D["NEWSND"] = np.sort(pair_r[fp] * shift + ft)   # when each receiver first got paid by each sender
    sorter = np.argsort(uniq_raw)
    sorted_raw = uniq_raw[sorter]
    rev_raw = R * n_acc + S
    pos = np.minimum(np.searchsorted(sorted_raw, rev_raw), n_pairs - 1)
    D["rev_code"] = np.where(sorted_raw[pos] == rev_raw, sorter[pos], -1)
    if use_age:
        fs = np.full(n_acc, np.iinfo(np.int32).max, dtype=np.int32)
        np.minimum.at(fs, S, T)
        np.minimum.at(fs, R, T)
        D["first_seen"] = fs
    log("Event tables ready")


def block_features(D, idx):
    ss = np.searchsorted
    shift = D["SHIFT"]
    s, r = D["S"][idx], D["R"][idx]
    tt = D["T"][idx].astype(np.int64)
    p, a = D["paid"][idx], D["recv"][idx]
    f = {}

    def hist(acct, tag):
        base = acct * shift
        for nm, (keys, pref) in (("out", D["OUT"]), ("in", D["IN"])):
            start = ss(keys, base)
            hi = ss(keys, base + tt)
            lo1 = ss(keys, base + np.maximum(tt - 60, 0))
            lo24 = ss(keys, base + np.maximum(tt - 1440, 0))
            f[f"{tag}_{nm}_cnt"] = hi - start
            f[f"{tag}_{nm}_amt"] = pref[hi] - pref[start]
            f[f"{tag}_{nm}_cnt_1h"] = hi - lo1
            f[f"{tag}_{nm}_cnt_24h"] = hi - lo24
            f[f"{tag}_{nm}_amt_24h"] = pref[hi] - pref[lo24]
            last = keys[np.maximum(hi - 1, 0)] - base
            f[f"{tag}_hrs_since_{nm}"] = np.where(hi > start, (tt - last) / 60.0, np.nan)

    hist(s, "s")
    hist(r, "r")
    with np.errstate(divide="ignore", invalid="ignore"):
        f["s_net_flow"] = f["s_in_amt"] - f["s_out_amt"]
        f["s_fwd_ratio_24h"] = np.where(f["s_in_amt_24h"] > 0, p / f["s_in_amt_24h"], np.nan)
        f["s_amt_vs_avg"] = np.where(f["s_out_cnt"] > 0, p / (f["s_out_amt"] / f["s_out_cnt"]), np.nan)
        f["r_amt_vs_avg"] = np.where(f["r_in_cnt"] > 0, a / (f["r_in_amt"] / f["r_in_cnt"]), np.nan)
        f["r_out_in_ratio"] = np.where(f["r_in_amt"] > 0, f["r_out_amt"] / f["r_in_amt"], np.nan)
        f["r_out_in_amt_24h"] = np.where(f["r_in_amt_24h"] > 0, f["r_out_amt_24h"] / f["r_in_amt_24h"], np.nan)
    pk = D["PAIR"]
    pc = D["pair_code"][idx] * shift
    f["pair_prior"] = ss(pk, pc + tt) - ss(pk, pc)
    rc = D["rev_code"][idx]
    rcs = np.maximum(rc, 0) * shift
    f["reverse_prior"] = np.where(rc >= 0, ss(pk, rcs + tt) - ss(pk, rcs), 0)
    f["s_uniq_receivers"] = ss(D["NEWREC"], s * shift + tt) - ss(D["NEWREC"], s * shift)
    f["r_uniq_senders"] = ss(D["NEWSND"], r * shift + tt) - ss(D["NEWSND"], r * shift)
    if D["use_age"]:
        f["s_age_hours"] = (tt - D["first_seen"][s]) / 60.0
        f["r_age_hours"] = (tt - D["first_seen"][r]) / 60.0
    f["amount_paid"], f["amount_received"] = p, a
    f["same_currency"] = (D["pcur"][idx] == D["rcur"][idx]).astype(np.float32)
    f["hour"] = D["hour"][idx]
    X = {}
    for k, v in f.items():
        v = np.asarray(v, dtype=np.float32)
        v[~np.isfinite(v)] = np.nan
        X[k] = v
    X = pd.DataFrame(X)
    for col, key in (("payment_format", "fmt"), ("paid_currency", "pcur"), ("recv_currency", "rcur")):
        X[col] = pd.Categorical.from_codes(D[key][idx], categories=D["cats"][key].names)
    return X


def build_X(D, idx):
    return pd.concat([block_features(D, idx[b:b + BLOCK]) for b in range(0, len(idx), BLOCK)],
                     ignore_index=True)


def score_rows(model, D, idx, features):
    out = np.empty(len(idx), dtype=np.float32)
    for b in range(0, len(idx), BLOCK):
        out[b:b + BLOCK] = model.predict_proba(block_features(D, idx[b:b + BLOCK])[features])[:, 1]
    return out


def metrics(y, s):
    pr = average_precision_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    rec = [float(tpr[fpr <= t].max()) if (fpr <= t).any() else 0.0 for t in (0.001, 0.01)]
    return pr, rec[0], rec[1]


def show(title, y, s):
    pr, r01, r1 = metrics(y, s)
    n = int(y.sum())
    print(f"\n===== {title} =====")
    print(f"Rows {len(y):,} | suspicious {n:,}")
    print(f"PR-AUC              : {pr:.4f}")
    print(f"Recall at FPR 0.1%  : {r01 * 100:.2f}%  (catches ~{int(r01 * n)} of {n})")
    print(f"Recall at FPR 1.0%  : {r1 * 100:.2f}%  (catches ~{int(r1 * n)} of {n})")


# --------------------------------------------------------------------------- train
def cmd_train(args):
    D = load_data(args.data, args)
    if D["y"] is None:
        raise SystemExit("Training needs a label column (--label-col).")
    prepare(D, args.use_age)
    T, y = D["T"], D["y"]
    cut_test = np.quantile(T, 1 - args.test_frac) if args.test_frac > 0 else T.max() + 1
    cut_valid = np.quantile(T, 1 - args.test_frac - args.valid_frac)
    fit_idx = np.flatnonzero(T < cut_valid)
    valid_idx = np.flatnonzero((T >= cut_valid) & (T < cut_test))
    test_idx = np.flatnonzero(T >= cut_test)
    keep = (y[fit_idx] == 1) | (np.random.default_rng(42).random(len(fit_idx)) < args.normal_frac)
    fit_rows = fit_idx[keep]
    log(f"Split by time: fit {len(fit_idx):,} | validation {len(valid_idx):,} | test {len(test_idx):,}")
    log(f"Training rows: {len(fit_rows):,} ({int(y[fit_rows].sum()):,} suspicious)")

    Xf = build_X(D, fit_rows)
    features = list(Xf.columns)
    Xv = build_X(D, valid_idx)
    log("Training LightGBM...")
    model = lgb.LGBMClassifier(random_state=42, **PARAMS)
    model.fit(Xf, y[fit_rows], eval_set=[(Xv, y[valid_idx])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    log(f"Trained: {model.best_iteration_} trees")
    show("VALIDATION", y[valid_idx], model.predict_proba(Xv)[:, 1])
    if len(test_idx):
        show("TEST (never used for training or tuning)", y[test_idx],
             score_rows(model, D, test_idx, features))

    gain = model.booster_.feature_importance(importance_type="gain")
    print("\nTop 12 features by gain:")
    for name, g in sorted(zip(features, gain), key=lambda x: -x[1])[:12]:
        print(f"  {name:22s} {g:14,.0f}")
    os.makedirs(os.path.dirname(args.model) or ".", exist_ok=True)
    joblib.dump({"model": model, "features": features, "use_age": args.use_age,
                 "categories": {k: v.names for k, v in D["cats"].items()},
                 "trained_on": os.path.basename(args.data)}, args.model)
    log(f"Saved {args.model}")


# --------------------------------------------------------------------------- score
def cmd_score(args):
    bundle = joblib.load(args.model)
    model, features = bundle["model"], bundle["features"]
    cats = {k: Cats(v) for k, v in bundle["categories"].items()}
    D = load_data(args.data, args, cats=cats)
    prepare(D, bundle["use_age"])
    N, y = D["N"], D["y"]
    scores = score_rows(model, D, np.arange(N), features)
    srt = np.sort(scores)
    thr_h = float(srt[min(int(N * (1 - args.high_rate)), N - 1)])
    thr_m = float(srt[min(int(N * (1 - args.medium_rate)), N - 1)])
    tier = np.where(scores >= thr_h, 2, np.where(scores >= thr_m, 1, 0)).astype(np.int8)
    log(f"Thresholds: High >= {thr_h:.4f} (top {args.high_rate * 100:g}%) | "
        f"Medium >= {thr_m:.4f} (top {args.medium_rate * 100:g}%)")
    if y is not None:
        show("EVALUATION ON THIS DATASET", y, scores)

    os.makedirs(args.out_dir, exist_ok=True)
    json.dump({"high_threshold": thr_h, "medium_threshold": thr_m, "high_rate": args.high_rate,
               "medium_rate": args.medium_rate, "model": os.path.basename(args.model)},
              open(f"{args.out_dir}/thresholds.json", "w"), indent=2)
    log("Building alerts with reasons...")
    sc, rc = D["sender_col"], D["receiver_col"]
    use = list(COLS.values()) + [sc, rc] + ([args.label_col] if D["has_label"] else [])
    parts, offset = [], 0
    for chunk in pd.read_csv(args.data, usecols=use, chunksize=CHUNK):
        n = len(chunk)
        sel = np.flatnonzero(tier[offset:offset + n] > 0)
        if len(sel):
            gidx = offset + sel
            X = block_features(D, gidx)[features]
            contrib = model.predict(X, pred_contrib=True)[:, :-1]
            top = np.argsort(-contrib, axis=1)[:, :3]
            xv = X.to_numpy(dtype=object)
            reasons = [" | ".join(pretty(features[j], xv[i, j]) for j in top[i] if contrib[i, j] > 0)
                       for i in range(len(sel))]
            sub = chunk.iloc[sel]
            parts.append(pd.DataFrame({
                "row_id": gidx, "timestamp": sub[COLS["time"]].astype(str).to_numpy(),
                "sender": sub[sc].astype(str).to_numpy(), "receiver": sub[rc].astype(str).to_numpy(),
                "amount_paid": sub[COLS["paid"]].to_numpy(), "paid_currency": sub[COLS["pcur"]].astype(str).to_numpy(),
                "amount_received": sub[COLS["recv"]].to_numpy(),
                "received_currency": sub[COLS["rcur"]].astype(str).to_numpy(),
                "payment_format": sub[COLS["fmt"]].astype(str).to_numpy(),
                "score": scores[gidx], "tier": np.where(tier[gidx] == 2, "High", "Medium"),
                "reasons": reasons,
                "is_suspicious": sub[args.label_col].to_numpy() if D["has_label"] else np.nan}))
        offset += n
    if not parts:
        raise SystemExit("No alerts were produced.")
    alerts = pd.concat(parts, ignore_index=True).sort_values("score", ascending=False)
    alerts["risk_pct"] = (np.searchsorted(srt, alerts["score"].to_numpy(), side="right") / N * 100).round(3)
    alerts["score"] = alerts["score"].round(4)
    alerts.to_csv(f"{args.out_dir}/alerts.csv", index=False)

    long = pd.concat([alerts.assign(account=alerts["sender"], role="sender"),
                      alerts.assign(account=alerts["receiver"], role="receiver")])
    acc = long.groupby("account").agg(
        alerts=("row_id", "count"), high_alerts=("tier", lambda x: int((x == "High").sum())),
        max_risk_pct=("risk_pct", "max"), as_sender=("role", lambda x: int((x == "sender").sum())),
        as_receiver=("role", lambda x: int((x == "receiver").sum())),
        first_alert=("timestamp", "min"), last_alert=("timestamp", "max")).reset_index()
    if y is not None:
        susp = set(alerts.loc[alerts["is_suspicious"] == 1, "sender"]) | set(alerts.loc[alerts["is_suspicious"] == 1, "receiver"])
        acc["linked_to_suspicious"] = acc["account"].isin(susp)
    else:
        acc["linked_to_suspicious"] = np.nan
    acc.sort_values(["high_alerts", "max_risk_pct", "alerts"], ascending=False).to_csv(
        f"{args.out_dir}/accounts.csv", index=False)

    print(f"\n===== ALERTS =====\nHigh: {(tier == 2).sum():,} | Medium: {(tier == 1).sum():,} "
          f"| accounts touched by a High alert: {int((acc['high_alerts'] > 0).sum()):,}")
    if y is not None:
        for name, code in (("High", 2), ("Medium", 1)):
            m = tier == code
            tp = int(y[m].sum())
            print(f"{name:7s} alerts {int(m.sum()):8,d} | real {tp:6,d} | precision {tp / max(int(m.sum()), 1) * 100:5.1f}%")
    print(f"\nSaved alerts.csv, accounts.csv, thresholds.json in {args.out_dir}")


def main():
    ap = argparse.ArgumentParser(description="MuleGuard train / score pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", required=True)
    common.add_argument("--model", default="model/mule_model.pkl")
    common.add_argument("--sender-col")
    common.add_argument("--receiver-col")
    common.add_argument("--label-col", default="Is Laundering")
    common.add_argument("--time-format", default="%Y/%m/%d %H:%M")
    tr = sub.add_parser("train", parents=[common])
    tr.add_argument("--valid-frac", type=float, default=0.12)
    tr.add_argument("--test-frac", type=float, default=0.20)
    tr.add_argument("--normal-frac", type=float, default=0.12)
    tr.add_argument("--use-age", action="store_true",
                    help="add account-age features (they depend on the data's start date)")
    sc = sub.add_parser("score", parents=[common])
    sc.add_argument("--out-dir", default="data/alerts")
    sc.add_argument("--high-rate", type=float, default=0.001)
    sc.add_argument("--medium-rate", type=float, default=0.01)
    args = ap.parse_args()
    {"train": cmd_train, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()