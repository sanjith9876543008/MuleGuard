"""
improve_model.py  -  next steps after lgbm_v5
EDIT THE CONFIG BLOCK, then run:  python improve_model.py
"""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.metrics import average_precision_score, roc_curve

warnings.filterwarnings("ignore")

# ===================== CONFIG (edit these) =====================
DATA_PATH   = "data/train.csv"      # your data file
TARGET      = "label"               # 0/1 column
TIME_COL    = "timestamp"           # a datetime or sortable number; None if no time column
ENTITY_COLS = []                    # e.g. ["user_id", "card_id"]; [] to skip
AMOUNT_COL  = None                  # e.g. "amount", or None
DROP_COLS   = []                    # ids or columns you don't want as features
TARGET_FPR  = 0.001                 # 0.1%
OUT_MODEL   = "model/lgbm_v6.pkl"
# ===============================================================

SETTINGS = {
    "B_lr02_l63":  dict(learning_rate=0.02, num_leaves=63),
    "D_lr03_l127": dict(learning_rate=0.03, num_leaves=127),
    "E_regular":   dict(learning_rate=0.03, num_leaves=63,
                        reg_lambda=5.0, min_child_samples=50,
                        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1),
}


def recall_at_fpr(y, p, fpr_target):
    fpr, tpr, thr = roc_curve(y, p)
    i = np.searchsorted(fpr, fpr_target, side="right") - 1
    return tpr[max(i, 0)], thr[max(i, 0)]


def add_entity_features(df):
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    t = pd.to_datetime(df[TIME_COL], errors="coerce") if not np.issubdtype(df[TIME_COL].dtype, np.number) else df[TIME_COL]
    for ent in ENTITY_COLS:
        g = df.groupby(ent)
        df[f"{ent}_prev_count"] = g.cumcount()
        gap = t.groupby(df[ent]).diff()
        df[f"{ent}_secs_since_last"] = gap.dt.total_seconds() if hasattr(gap, "dt") else gap
        if AMOUNT_COL:
            amt = df[AMOUNT_COL]
            past_mean = amt.groupby(df[ent]).transform(lambda s: s.shift().expanding().mean())
            past_std = amt.groupby(df[ent]).transform(lambda s: s.shift().expanding().std())
            df[f"{ent}_amt_past_mean"] = past_mean
            df[f"{ent}_amt_ratio"] = amt / (past_mean + 1e-9)
            df[f"{ent}_amt_z"] = (amt - past_mean) / (past_std + 1e-9)
            df[f"{ent}_amt_past_max"] = amt.groupby(df[ent]).transform(lambda s: s.shift().expanding().max())
    return df


def main():
    df = pd.read_csv(DATA_PATH)

    if TIME_COL and ENTITY_COLS:
        df = add_entity_features(df)
    elif TIME_COL:
        df = df.sort_values(TIME_COL).reset_index(drop=True)

    n = len(df)
    tr, va, te = df.iloc[: int(n * .70)].copy(), df.iloc[int(n * .70): int(n * .85)].copy(), df.iloc[int(n * .85):].copy()
    drop = set(DROP_COLS + [TARGET] + ([TIME_COL] if TIME_COL else []))
    feats = [c for c in df.columns if c not in drop]
    for c in feats:
        if df[c].dtype == object:
            for part in (tr, va, te):
                part[c] = part[c].astype("category")
    print(f"rows train/valid/test: {len(tr)}/{len(va)}/{len(te)} | features: {len(feats)}")

    dtr = lgb.Dataset(tr[feats], tr[TARGET])
    dva = lgb.Dataset(va[feats], va[TARGET], reference=dtr)

    models, vpreds, tpreds = {}, {}, {}
    for name, extra in SETTINGS.items():
        params = dict(objective="binary", metric="average_precision", verbose=-1,
                      num_threads=-1, **extra)
        m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        models[name] = m
        vpreds[name] = m.predict(va[feats], num_iteration=m.best_iteration)
        tpreds[name] = m.predict(te[feats], num_iteration=m.best_iteration)
        r1, _ = recall_at_fpr(va[TARGET], vpreds[name], .001)
        r2, _ = recall_at_fpr(va[TARGET], vpreds[name], .01)
        print(f"{name:12s} trees {m.best_iteration:4d} | PR-AUC "
              f"{average_precision_score(va[TARGET], vpreds[name]):.4f} | "
              f"rec@0.1% {r1:.2%} | rec@1% {r2:.2%}")

    rank = lambda p: pd.Series(p).rank(pct=True).values
    ens_v = np.mean([rank(p) for p in vpreds.values()], axis=0)
    ens_t = np.mean([rank(p) for p in tpreds.values()], axis=0)
    r1, thr = recall_at_fpr(va[TARGET], ens_v, TARGET_FPR)
    r2, _ = recall_at_fpr(va[TARGET], ens_v, .01)
    print(f"{'ENSEMBLE':12s} PR-AUC {average_precision_score(va[TARGET], ens_v):.4f} | "
          f"rec@0.1% {r1:.2%} | rec@1% {r2:.2%}")

    pred_pos = ens_t >= thr
    y_te = te[TARGET].values
    tp = (pred_pos & (y_te == 1)).sum()
    fp = (pred_pos & (y_te == 0)).sum()
    print(f"\nTEST @ valid-chosen threshold: recall {tp / max(y_te.sum(), 1):.2%} | "
          f"FPR {fp / max((y_te == 0).sum(), 1):.3%} | "
          f"PR-AUC {average_precision_score(y_te, ens_t):.4f}")

    imp = pd.DataFrame({
        n_: pd.Series(m.feature_importance("gain"), index=feats) for n_, m in models.items()
    }).mean(axis=1).sort_values(ascending=False)
    print("\nTop 20 features by gain:\n", imp.head(20).round(0).to_string())
    zero = imp[imp == 0].index.tolist()
    print(f"\nUseless features (zero gain): {len(zero)} -> {zero[:30]}")

    va = va.assign(score=ens_v)
    pos = va[va[TARGET] == 1]
    missed = pos[pos["score"] < thr]
    caught = pos[pos["score"] >= thr]
    print(f"\nMissed {len(missed)} of {len(pos)} positives. Biggest differences (missed vs caught):")
    num = [c for c in feats if pd.api.types.is_numeric_dtype(va[c])]
    diff = ((missed[num].mean() - caught[num].mean()) / (va[num].std() + 1e-9)).abs()
    print(diff.sort_values(ascending=False).head(10).round(2).to_string())
    missed.to_csv("missed_positives.csv", index=False)
    print("Saved missed_positives.csv")

    joblib.dump({"models": models, "features": feats, "threshold": thr}, OUT_MODEL)
    print(f"Saved {OUT_MODEL}")


if __name__ == "__main__":
    main()