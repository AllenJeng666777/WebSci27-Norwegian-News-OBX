"""
run_e2a_intraday.py
-------------------
E2a_intraday: morning vs afternoon split av Cardiff sentiment + crime_share.

Konvertering: published_utc -> Europe/Oslo time
  morning   = før 09:00 Oslo (før børsåpning)
  afternoon = 09:00–16:30 Oslo (under børsens åpningstid)
  later     = etter 16:30 (droppes – etter close)

For hver dag og hver tidsperiode (morning, afternoon):
  fear_mean       = mean(fear)  over artiklene i perioden
  joy_minus_fear  = mean(joy)  - mean(fear)
  crime_share     = andel av artikler med theme == "crime"

Dager uten artikler i en periode -> fyll med 0.

Pool: 56 E1 base features + 6 intraday-features = 62 features
Sammenlignes mot E2a (56 + 3 daglige Cardiff = 59 features).

Rapporter: DA, MAE, F1 Down (per fold + snitt + OOF), pluss BalAcc, F1 macro, R² for fullstendighet.
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              balanced_accuracy_score, f1_score)
import os

# ── Config ────────────────────────────────────────────────────────────
BASE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
ALPHAS   = np.logspace(-4, 4, 25)
N_SPLITS = 5
DROP_MKT = {"date", "ret_next", "Direction_Label", "ret"}

MORNING_END  = 9     # før 09:00 Oslo
AFTERNOON_END = 16   # før 16:30 Oslo, vi tar 16:30 ved også å sjekke minutter

# ── 1) Last per-artikkel Cardiff + nyhetskorpus med tema ──────────────
print("Loading article scores + news corpus...")
art = pd.read_parquet(f"{BASE}/cardiff_article_scores.csv")  # parquet-format med .csv-extension
art["published_utc"] = pd.to_datetime(art["published_utc"], utc=True, errors="coerce")
art = art.dropna(subset=["published_utc"]).copy()

news = pd.read_csv(f"{BASE}/combined_news_dataset_filled.csv",
                   usecols=["id", "theme"], low_memory=False)
art = art.merge(news, on="id", how="left")
print(f"  N articles m/timestamp + theme: {len(art)}")

# ── 2) Konverter til Oslo tid, klassifiser periode ────────────────────
art["oslo"]     = art["published_utc"].dt.tz_convert("Europe/Oslo")
art["date"]     = art["oslo"].dt.date
art["hour"]     = art["oslo"].dt.hour
art["minute"]   = art["oslo"].dt.minute

def label_period(h, m):
    if h < MORNING_END:
        return "morning"
    if h < AFTERNOON_END or (h == AFTERNOON_END and m <= 30):
        return "afternoon"
    return "later"

art["period"] = [label_period(h, m) for h, m in zip(art["hour"], art["minute"])]
print(f"  Period counts: {art['period'].value_counts().to_dict()}")

# Behold bare morning + afternoon
art = art[art["period"].isin(["morning", "afternoon"])].copy()

# ── 3) Aggregér per dag × periode ─────────────────────────────────────
def agg_period(grp):
    return pd.Series({
        "fear_mean":      grp["fear"].mean(),
        "joy_mean":       grp["joy"].mean(),
        "crime_share":    (grp["theme"] == "crime").mean(),
        "n_articles":     len(grp),
    })

daily_period = (art.groupby(["date", "period"], as_index=False)
                  .apply(agg_period, include_groups=False)
                  .reset_index(drop=True))
print(f"  Daily-period rows: {len(daily_period)}")

# Pivot til wide form: én rad per dato, kolonner per periode
wide = daily_period.pivot(index="date", columns="period").reset_index()
wide.columns = ["date"] + [f"{stat}_{per}" for stat, per in wide.columns[1:]]

# Beregn joy_minus_fear per periode
wide["joy_minus_fear_morning"]   = wide["joy_mean_morning"]   - wide["fear_mean_morning"]
wide["joy_minus_fear_afternoon"] = wide["joy_mean_afternoon"] - wide["fear_mean_afternoon"]

INTRADAY_FEATURES = [
    "fear_mean_morning", "fear_mean_afternoon",
    "joy_minus_fear_morning", "joy_minus_fear_afternoon",
    "crime_share_morning", "crime_share_afternoon",
]
wide[INTRADAY_FEATURES] = wide[INTRADAY_FEATURES].fillna(0)
print(f"  Intraday features: {INTRADAY_FEATURES}")

# ── 4) Bygg E1 baseline (56 features) ─────────────────────────────────
df_mkt = pd.read_csv(f"{BASE}/model_ready.csv")
df_mkt["date"] = pd.to_datetime(df_mkt["date"]).dt.date
feat_e1 = [c for c in df_mkt.columns if c not in DROP_MKT]
for c in feat_e1 + ["ret_next"]:
    df_mkt[c] = pd.to_numeric(df_mkt[c], errors="coerce")
df_mkt = df_mkt.dropna(subset=feat_e1 + ["ret_next"]).reset_index(drop=True)
print(f"  E1 base pool: {len(feat_e1)} features, N={len(df_mkt)}")

# ── 5) E2a_intraday: 56 + 6 intraday = 62 features ────────────────────
df = df_mkt.merge(wide[["date"] + INTRADAY_FEATURES], on="date", how="left")
df[INTRADAY_FEATURES] = df[INTRADAY_FEATURES].fillna(0)
feat_e2a_intraday = feat_e1 + INTRADAY_FEATURES
print(f"  E2a_intraday total features: {len(feat_e2a_intraday)}")

# ── 6) CV ─────────────────────────────────────────────────────────────
def metrics(yt, yp):
    yd = (yt > 0).astype(int); pd_ = (yp > 0).astype(int)
    return dict(
        MAE=mean_absolute_error(yt, yp),
        RMSE=np.sqrt(mean_squared_error(yt, yp)),
        R2=r2_score(yt, yp),
        DA=float(np.mean(yd == pd_)),
        BalAcc=balanced_accuracy_score(yd, pd_),
        F1_macro=f1_score(yd, pd_, average="macro", zero_division=0),
        F1_up=f1_score(yd, pd_, pos_label=1, zero_division=0),
        F1_down=f1_score(yd, pd_, pos_label=0, zero_division=0),
    )

X = df[feat_e2a_intraday]; y = df["ret_next"]
tscv = TimeSeriesSplit(n_splits=N_SPLITS)
rows = []; yt_all = []; yp_all = []

for fold, (tr, te) in enumerate(tscv.split(X), 1):
    pipe_cv = Pipeline([("s", StandardScaler()), ("rcv", RidgeCV(alphas=ALPHAS))])
    pipe_cv.fit(X.iloc[tr], y.iloc[tr])
    alpha = pipe_cv.named_steps["rcv"].alpha_
    pipe = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=alpha))])
    pipe.fit(X.iloc[tr], y.iloc[tr])
    pred = pipe.predict(X.iloc[te])

    m = metrics(y.iloc[te].values, pred)
    m.update(fold=fold, alpha=alpha, n_train=len(tr), n_test=len(te),
             test_start=str(df.iloc[te]["date"].min())[:7],
             test_end=str(df.iloc[te]["date"].max())[:7])
    rows.append(m)
    yt_all.extend(y.iloc[te].values); yp_all.extend(pred)

fold_df = pd.DataFrame(rows)

# OOF
yt = np.array(yt_all); yp = np.array(yp_all)
n = len(yt); correct = int(((yt > 0) == (yp > 0)).sum())
p50  = binomtest(correct, n, p=0.50,  alternative="greater").pvalue
p572 = binomtest(correct, n, p=0.572, alternative="greater").pvalue
oof = metrics(yt, yp)

# ── 7) Print + save ───────────────────────────────────────────────────
print("\n" + "="*70)
print(f"E2a_intraday  |  56 + 6 intraday = {len(feat_e2a_intraday)} features  |  N_oof={n}")
print("="*70)
show_cols = ["fold","alpha","n_train","n_test","MAE","RMSE","R2",
             "DA","BalAcc","F1_macro","F1_up","F1_down"]
print(fold_df[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nMean over folds:")
for c in ["MAE","RMSE","R2","DA","BalAcc","F1_macro","F1_up","F1_down"]:
    print(f"  {c:<10}: {fold_df[c].mean():.4f}  ± {fold_df[c].std():.4f}")
print(f"\nOOF ({correct}/{n}):")
print(f"  DA           : {oof['DA']:.4f}")
print(f"  p vs 50%     : {p50:.4f}")
print(f"  p vs 57.2%   : {p572:.4f}")
print(f"  MAE          : {oof['MAE']:.6f}")
print(f"  BalAcc       : {oof['BalAcc']:.4f}")
print(f"  F1 macro     : {oof['F1_macro']:.4f}")
print(f"  F1 up        : {oof['F1_up']:.4f}")
print(f"  F1 down      : {oof['F1_down']:.4f}")

# ── 8) Sammenligning mot E2a ──────────────────────────────────────────
print("\n" + "="*70)
print("SAMMENLIGNING:  E2a (daglig Cardiff)  vs  E2a_intraday (morning+afternoon)")
print("="*70)
e2a = pd.read_csv(f"{OUT_DIR}/E2a_folds.csv")
print(f"\n{'Metric':<10} {'E2a (59)':>10} {'E2a_intraday (62)':>20} {'Diff':>10}")
for c in ["DA", "MAE", "BalAcc", "F1_macro", "F1_down"]:
    a = e2a[c].mean(); b = fold_df[c].mean()
    print(f"{c:<10} {a:>10.4f} {b:>20.4f} {b-a:>+10.4f}")

# OOF DA fra E2a (genberegnet for konsistens)
e2a_oof_da = 0.5459    # fra tidligere kjøring
print(f"\nOOF DA:  E2a={e2a_oof_da:.4f}  E2a_intraday={oof['DA']:.4f}  diff={oof['DA']-e2a_oof_da:+.4f}")

fold_df["experiment"] = "E2a_intraday"
fold_df.to_csv(f"{OUT_DIR}/E2a_intraday_folds.csv", index=False)
print(f"\nSaved: {OUT_DIR}/E2a_intraday_folds.csv")
