"""
run_all_experiments.py
-----------------------
Runs all six experiments consistently with the 56-feature baseline
(model_ready.csv minus {date, ret_next, Direction_Label, ret}).

Experiments:
  E1a : Ridge, all 56 features
  E1b : Ridge, top-15 per fold (from 56)
  E2a : Ridge, 56 + 3 Cardiff   = 59 features
  E2b : Ridge, 56 + 9 Alexandria = 65 features
  E3a : Ridge + PCA-5 on MiniLM-384 embeddings  (inner join, ~515 obs)
  E3b : Ridge + PCA-5 on NB-SBERT-768 embeddings (inner join, ~515 obs)

Saves:
  ols_output/all_experiments_folds.csv   (per-fold metrics for all experiments)
  ols_output/all_experiments_summary.csv (aggregated summary table)
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    balanced_accuracy_score, f1_score,
)
import os

# ── Config ────────────────────────────────────────────────────────────
BASE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
os.makedirs(OUT_DIR, exist_ok=True)

ALPHAS   = np.logspace(-4, 4, 25)
N_SPLITS = 5
TOP_K    = 15
N_PCS    = 5
DROP_MKT = {"date", "ret_next", "Direction_Label", "ret"}

CARDIFF_FEATURES = ["fear_mean", "fear_max", "joy_minus_fear"]
ALEX_9 = [
    "fear_mean", "joy_mean", "anger_mean", "anticipation_mean",
    "valence_mean", "threat_mean", "joy_minus_fear_mean",
    "sadness_mean", "entropy_mean",
]


# ── Helpers ───────────────────────────────────────────────────────────
def fold_metrics(y_true, y_pred):
    mae    = mean_absolute_error(y_true, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    r2     = r2_score(y_true, y_pred)
    yd     = (y_true > 0).astype(int)
    pd_    = (y_pred > 0).astype(int)
    da     = float(np.mean(yd == pd_))
    bal    = balanced_accuracy_score(yd, pd_)
    f1mac  = f1_score(yd, pd_, average="macro",  zero_division=0)
    f1up   = f1_score(yd, pd_, pos_label=1,       zero_division=0)
    f1dn   = f1_score(yd, pd_, pos_label=0,       zero_division=0)
    return dict(MAE=mae, RMSE=rmse, R2=r2,
                DA=da, BalAcc=bal, F1_macro=f1mac,
                F1_up=f1up, F1_down=f1dn)


def run_standard(label, df, features, y_col="ret_next"):
    """Standard Ridge CV (E1a, E2a, E2b)."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    X    = df[features]
    y    = df[y_col]
    rows = []; yt_all = []; yp_all = []

    for fold, (tr, te) in enumerate(tscv.split(X), start=1):
        pipe_cv = Pipeline([("sc", StandardScaler()), ("rcv", RidgeCV(alphas=ALPHAS))])
        pipe_cv.fit(X.iloc[tr], y.iloc[tr])
        alpha = pipe_cv.named_steps["rcv"].alpha_
        pipe  = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=alpha))])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred  = pipe.predict(X.iloc[te])

        m = fold_metrics(y.iloc[te].values, pred)
        m.update(fold=fold, alpha=alpha, n_train=len(tr), n_test=len(te),
                 test_start=str(df.iloc[te]["date"].min())[:7],
                 test_end=  str(df.iloc[te]["date"].max())[:7])
        rows.append(m)
        yt_all.extend(y.iloc[te].values); yp_all.extend(pred)

    return pd.DataFrame(rows), np.array(yt_all), np.array(yp_all)


def run_topk(label, df, features, y_col="ret_next"):
    """Ridge top-K per fold (E1b)."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    X    = df[features]
    y    = df[y_col]
    rows = []; yt_all = []; yp_all = []

    for fold, (tr, te) in enumerate(tscv.split(X), start=1):
        # 1) alpha selection
        pipe_cv = Pipeline([("sc", StandardScaler()), ("rcv", RidgeCV(alphas=ALPHAS))])
        pipe_cv.fit(X.iloc[tr], y.iloc[tr])
        alpha = pipe_cv.named_steps["rcv"].alpha_

        # 2) rank features on training fold
        pipe_full = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=alpha))])
        pipe_full.fit(X.iloc[tr], y.iloc[tr])
        top_idx  = np.argsort(-np.abs(pipe_full.named_steps["r"].coef_))[:TOP_K]
        top_feat = [features[i] for i in top_idx]

        # 3) final model on top-K
        pipe_top = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=alpha))])
        pipe_top.fit(X.iloc[tr][top_feat], y.iloc[tr])
        pred = pipe_top.predict(X.iloc[te][top_feat])

        m = fold_metrics(y.iloc[te].values, pred)
        m.update(fold=fold, alpha=alpha, n_train=len(tr), n_test=len(te),
                 test_start=str(df.iloc[te]["date"].min())[:7],
                 test_end=  str(df.iloc[te]["date"].max())[:7],
                 top_features=",".join(top_feat))
        rows.append(m)
        yt_all.extend(y.iloc[te].values); yp_all.extend(pred)

    return pd.DataFrame(rows), np.array(yt_all), np.array(yp_all)


def run_pca(label, df_combined, y_arr, n_pcs=N_PCS):
    """Ridge + PCA CV (E3a, E3b)."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    rows = []; yt_all = []; yp_all = []

    for fold, (tr, te) in enumerate(tscv.split(df_combined), start=1):
        X_tr, X_te = df_combined[tr], df_combined[te]
        y_tr, y_te = y_arr[tr],       y_arr[te]

        pipe_cv = Pipeline([("sc", StandardScaler()),
                            ("pca", PCA(n_components=n_pcs, random_state=42)),
                            ("rcv", RidgeCV(alphas=ALPHAS))])
        pipe_cv.fit(X_tr, y_tr)
        alpha = pipe_cv.named_steps["rcv"].alpha_

        pipe = Pipeline([("sc", StandardScaler()),
                         ("pca", PCA(n_components=n_pcs, random_state=42)),
                         ("r",   Ridge(alpha=alpha))])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)

        m = fold_metrics(y_te, pred)
        m.update(fold=fold, alpha=alpha, n_train=len(tr), n_test=len(te))
        rows.append(m)
        yt_all.extend(y_te); yp_all.extend(pred)

    return pd.DataFrame(rows), np.array(yt_all), np.array(yp_all)


def oof_stats(yt, yp):
    n       = len(yt)
    correct = int(np.sum((yt > 0) == (yp > 0)))
    oof_da  = correct / n
    p50     = binomtest(correct, n, p=0.50,  alternative="greater").pvalue
    p572    = binomtest(correct, n, p=0.572, alternative="greater").pvalue
    yd      = (yt > 0).astype(int)
    pd_     = (yp > 0).astype(int)
    bal     = balanced_accuracy_score(yd, pd_)
    f1mac   = f1_score(yd, pd_, average="macro",  zero_division=0)
    f1up    = f1_score(yd, pd_, pos_label=1,       zero_division=0)
    f1dn    = f1_score(yd, pd_, pos_label=0,       zero_division=0)
    mae     = mean_absolute_error(yt, yp)
    rmse    = np.sqrt(mean_squared_error(yt, yp))
    r2      = r2_score(yt, yp)
    return dict(n=n, correct=correct, OOF_DA=oof_da,
                p_vs_50=p50, p_vs_572=p572,
                OOF_MAE=mae, OOF_RMSE=rmse, OOF_R2=r2,
                OOF_BalAcc=bal, OOF_F1mac=f1mac,
                OOF_F1up=f1up, OOF_F1dn=f1dn)


def print_experiment(label, n_feat, fold_df, oof):
    mc = ["MAE","RMSE","R2","DA","BalAcc","F1_macro","F1_up","F1_down"]
    print(f"\n{'='*70}")
    print(f"{label}  |  N={oof['n']}  features={n_feat}")
    print(f"{'='*70}")
    show_cols = ["fold","alpha","n_train","n_test","MAE","RMSE","R2",
                 "DA","BalAcc","F1_macro","F1_up","F1_down"]
    show_cols = [c for c in show_cols if c in fold_df.columns]
    print(fold_df[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nMean over folds:")
    for c in mc:
        if c in fold_df.columns:
            print(f"  {c:<12}: {fold_df[c].mean():.4f}  ± {fold_df[c].std():.4f}")
    print(f"\nOOF total ({oof['correct']}/{oof['n']}):")
    print(f"  OOF DA       : {oof['OOF_DA']:.4f}")
    print(f"  p vs 50%     : {oof['p_vs_50']:.4f}")
    print(f"  p vs 57.2%   : {oof['p_vs_572']:.4f}")
    print(f"  OOF MAE      : {oof['OOF_MAE']:.6f}")
    print(f"  OOF RMSE     : {oof['OOF_RMSE']:.6f}")
    print(f"  OOF R²       : {oof['OOF_R2']:.4f}")
    print(f"  OOF BalAcc   : {oof['OOF_BalAcc']:.4f}")
    print(f"  OOF F1 macro : {oof['OOF_F1mac']:.4f}")
    print(f"  OOF F1 up    : {oof['OOF_F1up']:.4f}")
    print(f"  OOF F1 down  : {oof['OOF_F1dn']:.4f}")


# ── Load base data ────────────────────────────────────────────────────
df_mkt = pd.read_csv(f"{BASE}/model_ready.csv")
df_mkt["date"] = pd.to_datetime(df_mkt["date"]).dt.date
df_mkt = df_mkt.sort_values("date").reset_index(drop=True)
feat_e1 = [c for c in df_mkt.columns if c not in DROP_MKT]
print(f"E1 base pool: {len(feat_e1)} features")

for c in feat_e1 + ["ret_next"]:
    df_mkt[c] = pd.to_numeric(df_mkt[c], errors="coerce")
df_mkt = df_mkt.dropna(subset=feat_e1 + ["ret_next"]).reset_index(drop=True)
print(f"N after dropna: {len(df_mkt)}")


# ── E1a ───────────────────────────────────────────────────────────────
print("\n>>> E1a"); n_e1a = len(feat_e1)
fd_e1a, yt_e1a, yp_e1a = run_standard("E1a", df_mkt, feat_e1)
oof_e1a = oof_stats(yt_e1a, yp_e1a)
print_experiment("E1a – Ridge (all 56 features)", n_e1a, fd_e1a, oof_e1a)
fd_e1a["experiment"] = "E1a"
fd_e1a.to_csv(f"{OUT_DIR}/E1a_folds.csv", index=False)


# ── E1b ───────────────────────────────────────────────────────────────
print("\n>>> E1b"); n_e1b = TOP_K
fd_e1b, yt_e1b, yp_e1b = run_topk("E1b", df_mkt, feat_e1)
oof_e1b = oof_stats(yt_e1b, yp_e1b)
print_experiment(f"E1b – Ridge top-{TOP_K} per fold", n_e1b, fd_e1b, oof_e1b)
fd_e1b["experiment"] = "E1b"
fd_e1b.to_csv(f"{OUT_DIR}/E1b_folds.csv", index=False)


# ── E2a ───────────────────────────────────────────────────────────────
df_cardiff = pd.read_parquet(f"{BASE}/cardiff_daily_fear_joy.parquet")
df_cardiff["date"] = pd.to_datetime(df_cardiff["date"]).dt.date
df_e2a = df_mkt.merge(df_cardiff[["date"] + CARDIFF_FEATURES], on="date", how="left")
df_e2a[CARDIFF_FEATURES] = df_e2a[CARDIFF_FEATURES].fillna(0)
df_e2a = df_e2a.dropna(subset=["ret_next"]).reset_index(drop=True)
feat_e2a = feat_e1 + CARDIFF_FEATURES

print("\n>>> E2a"); n_e2a = len(feat_e2a)
fd_e2a, yt_e2a, yp_e2a = run_standard("E2a", df_e2a, feat_e2a)
oof_e2a = oof_stats(yt_e2a, yp_e2a)
print_experiment("E2a – Ridge (56 + 3 Cardiff = 59)", n_e2a, fd_e2a, oof_e2a)
fd_e2a["experiment"] = "E2a"
fd_e2a.to_csv(f"{OUT_DIR}/E2a_folds.csv", index=False)


# ── E2b ───────────────────────────────────────────────────────────────
df_alex = pd.read_parquet(f"{BASE}/alexandria_daily_emotions.parquet")
df_alex["date"] = pd.to_datetime(df_alex["date"]).dt.date
df_e2b = df_mkt.merge(df_alex[["date"] + ALEX_9], on="date", how="left")
df_e2b[ALEX_9] = df_e2b[ALEX_9].fillna(0)
df_e2b = df_e2b.dropna(subset=["ret_next"]).reset_index(drop=True)
feat_e2b = feat_e1 + ALEX_9

print("\n>>> E2b"); n_e2b = len(feat_e2b)
fd_e2b, yt_e2b, yp_e2b = run_standard("E2b", df_e2b, feat_e2b)
oof_e2b = oof_stats(yt_e2b, yp_e2b)
print_experiment("E2b – Ridge (56 + 9 Alexandria = 65)", n_e2b, fd_e2b, oof_e2b)
fd_e2b["experiment"] = "E2b"
fd_e2b.to_csv(f"{OUT_DIR}/E2b_folds.csv", index=False)


# ── E3a ───────────────────────────────────────────────────────────────
df_emb3a = pd.read_parquet(f"{BASE}/E3_daily_embeddings.parquet")
df_emb3a["date"] = pd.to_datetime(df_emb3a["date"]).dt.date
emb_cols_3a = [c for c in df_emb3a.columns if c.startswith("emb_")]
df_e3a = df_mkt.merge(df_emb3a, on="date", how="inner").sort_values("date").reset_index(drop=True)
for c in feat_e1 + emb_cols_3a + ["ret_next"]:
    df_e3a[c] = pd.to_numeric(df_e3a[c], errors="coerce")
df_e3a = df_e3a.dropna(subset=feat_e1 + emb_cols_3a + ["ret_next"]).reset_index(drop=True)

X_e3a = np.hstack([df_e3a[feat_e1].values, df_e3a[emb_cols_3a].values])
y_e3a = df_e3a["ret_next"].values
n_e3a_feat = len(feat_e1) + N_PCS  # PCA reduces emb to N_PCS

print(f"\n>>> E3a  N={len(df_e3a)}, raw dims={X_e3a.shape[1]}, after PCA={n_e3a_feat}")
fd_e3a, yt_e3a, yp_e3a = run_pca("E3a", X_e3a, y_e3a)
# add date cols manually
for i, (_, te) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(X_e3a)):
    fd_e3a.loc[i, "test_start"] = str(df_e3a.iloc[te]["date"].min())[:7]
    fd_e3a.loc[i, "test_end"]   = str(df_e3a.iloc[te]["date"].max())[:7]
oof_e3a = oof_stats(yt_e3a, yp_e3a)
print_experiment(f"E3a – Ridge + PCA-{N_PCS} MiniLM-384 (56+5={n_e3a_feat})", n_e3a_feat, fd_e3a, oof_e3a)
fd_e3a["experiment"] = "E3a"
fd_e3a.to_csv(f"{OUT_DIR}/E3a_folds.csv", index=False)


# ── E3b ───────────────────────────────────────────────────────────────
df_emb3b = pd.read_parquet(f"{BASE}/E3b_daily_embeddings.parquet")
df_emb3b["date"] = pd.to_datetime(df_emb3b["date"]).dt.date
emb_cols_3b = [c for c in df_emb3b.columns if c.startswith("emb_")]
df_e3b = df_mkt.merge(df_emb3b, on="date", how="inner").sort_values("date").reset_index(drop=True)
for c in feat_e1 + emb_cols_3b + ["ret_next"]:
    df_e3b[c] = pd.to_numeric(df_e3b[c], errors="coerce")
df_e3b = df_e3b.dropna(subset=feat_e1 + emb_cols_3b + ["ret_next"]).reset_index(drop=True)

X_e3b = np.hstack([df_e3b[feat_e1].values, df_e3b[emb_cols_3b].values])
y_e3b = df_e3b["ret_next"].values
n_e3b_feat = len(feat_e1) + N_PCS

print(f"\n>>> E3b  N={len(df_e3b)}, raw dims={X_e3b.shape[1]}, after PCA={n_e3b_feat}")
fd_e3b, yt_e3b, yp_e3b = run_pca("E3b", X_e3b, y_e3b)
for i, (_, te) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(X_e3b)):
    fd_e3b.loc[i, "test_start"] = str(df_e3b.iloc[te]["date"].min())[:7]
    fd_e3b.loc[i, "test_end"]   = str(df_e3b.iloc[te]["date"].max())[:7]
oof_e3b = oof_stats(yt_e3b, yp_e3b)
print_experiment(f"E3b – Ridge + PCA-{N_PCS} NB-SBERT-768 (56+5={n_e3b_feat})", n_e3b_feat, fd_e3b, oof_e3b)
fd_e3b["experiment"] = "E3b"
fd_e3b.to_csv(f"{OUT_DIR}/E3b_folds.csv", index=False)


# ── Summary table ─────────────────────────────────────────────────────
mc = ["MAE","RMSE","R2","DA","BalAcc","F1_macro"]

experiments = [
    ("E1a", n_e1a, fd_e1a, oof_e1a),
    ("E1b", n_e1b, fd_e1b, oof_e1b),
    ("E2a", n_e2a, fd_e2a, oof_e2a),
    ("E2b", n_e2b, fd_e2b, oof_e2b),
    ("E3a", n_e3a_feat, fd_e3a, oof_e3a),
    ("E3b", n_e3b_feat, fd_e3b, oof_e3b),
]

summary_rows = []
for name, nf, fd, oof in experiments:
    row = {"Experiment": name, "Features": nf, "N_oof": oof["n"]}
    for c in mc:
        if c in fd.columns:
            row[f"{c}_mean"] = fd[c].mean()
            row[f"{c}_std"]  = fd[c].std()
    row["OOF_DA"]     = oof["OOF_DA"]
    row["p_vs_50"]    = oof["p_vs_50"]
    row["p_vs_572"]   = oof["p_vs_572"]
    row["OOF_BalAcc"] = oof["OOF_BalAcc"]
    row["OOF_F1mac"]  = oof["OOF_F1mac"]
    row["OOF_F1up"]   = oof["OOF_F1up"]
    row["OOF_F1dn"]   = oof["OOF_F1dn"]
    # alpha per fold
    alphas = fd["alpha"].tolist()
    row["alphas"] = " | ".join(f"{a:.0f}" for a in alphas)
    # per-fold DA
    da_folds = fd["DA"].tolist()
    row["DA_folds"] = " | ".join(f"{d:.4f}" for d in da_folds)
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(f"{OUT_DIR}/all_experiments_summary.csv", index=False)

# Combine all fold CSVs
all_folds = pd.concat([fd_e1a, fd_e1b, fd_e2a, fd_e2b, fd_e3a, fd_e3b],
                       ignore_index=True)
all_folds.to_csv(f"{OUT_DIR}/all_experiments_folds.csv", index=False)

print(f"\n\n{'='*70}")
print("COMBINED OVERVIEW")
print(f"{'='*70}")
print(f"\n{'Exp':<6} {'Feat':>5} {'N':>4} | {'MAE':>8} {'RMSE':>8} {'R2':>7} "
      f"{'DA':>7} {'BalAcc':>7} {'F1mac':>7} | {'p_50':>7} {'p_572':>7} | Alphas per fold")
print("-"*110)
for _, r in summary_df.iterrows():
    print(f"{r['Experiment']:<6} {int(r['Features']):>5} {int(r['N_oof']):>4} | "
          f"{r['MAE_mean']:>8.5f} {r['RMSE_mean']:>8.5f} {r['R2_mean']:>7.4f} "
          f"{r['OOF_DA']:>7.4f} {r['OOF_BalAcc']:>7.4f} {r['OOF_F1mac']:>7.4f} | "
          f"{r['p_vs_50']:>7.4f} {r['p_vs_572']:>7.4f} | {r['alphas']}")

print(f"\nDA per fold:")
for _, r in summary_df.iterrows():
    print(f"  {r['Experiment']:<6}: {r['DA_folds']}")

print(f"\nSaved: {OUT_DIR}/all_experiments_summary.csv")
print(f"Saved: {OUT_DIR}/all_experiments_folds.csv")
print(f"Saved: E1a/E1b/E2a/E2b/E3a/E3b_folds.csv")
