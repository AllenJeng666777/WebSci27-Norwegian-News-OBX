"""
run_diebold_mariano.py
----------------------
Kjører alle 6 eksperimenter, fanger OOF-prediksjoner, og kjører
parvis Diebold-Mariano-test på kvadrerte feil.

Output:
  ols_output/oof_predictions.csv   (kolonner: date, y_true, E1a, E1b, E2a, E2b, E3a, E3b)
  ols_output/dm_pvalues.csv        (6x6 p-verdimatrise)
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV

BASE     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output")
ALPHAS   = np.logspace(-4, 4, 25)
N_SPLITS = 5; TOP_K = 15; N_PCS = 5
DROP_MKT = {"date","ret_next","Direction_Label","ret"}
CARDIFF  = ["fear_mean","fear_max","joy_minus_fear"]
ALEX_9   = ["fear_mean","joy_mean","anger_mean","anticipation_mean",
            "valence_mean","threat_mean","joy_minus_fear_mean","sadness_mean","entropy_mean"]


def oof_standard(df, feats):
    tscv = TimeSeriesSplit(n_splits=N_SPLITS); X,y = df[feats], df["ret_next"]
    yt, yp, dates = [], [], []
    for tr, te in tscv.split(X):
        pc = Pipeline([("s",StandardScaler()), ("rcv",RidgeCV(alphas=ALPHAS))]).fit(X.iloc[tr], y.iloc[tr])
        a  = pc.named_steps["rcv"].alpha_
        p  = Pipeline([("s",StandardScaler()), ("r",Ridge(alpha=a))]).fit(X.iloc[tr], y.iloc[tr])
        yt.extend(y.iloc[te].values); yp.extend(p.predict(X.iloc[te]))
        dates.extend(df.iloc[te]["date"].values)
    return np.array(yt), np.array(yp), dates

def oof_topk(df, feats):
    tscv = TimeSeriesSplit(n_splits=N_SPLITS); X,y = df[feats], df["ret_next"]
    yt, yp, dates = [], [], []
    for tr, te in tscv.split(X):
        pc = Pipeline([("s",StandardScaler()), ("rcv",RidgeCV(alphas=ALPHAS))]).fit(X.iloc[tr], y.iloc[tr])
        a  = pc.named_steps["rcv"].alpha_
        pf = Pipeline([("s",StandardScaler()), ("r",Ridge(alpha=a))]).fit(X.iloc[tr], y.iloc[tr])
        idx= np.argsort(-np.abs(pf.named_steps["r"].coef_))[:TOP_K]
        tf = [feats[i] for i in idx]
        pt = Pipeline([("s",StandardScaler()), ("r",Ridge(alpha=a))]).fit(X.iloc[tr][tf], y.iloc[tr])
        yt.extend(y.iloc[te].values); yp.extend(pt.predict(X.iloc[te][tf]))
        dates.extend(df.iloc[te]["date"].values)
    return np.array(yt), np.array(yp), dates

def oof_pca(df, Xc, y_arr):
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    yt, yp, dates = [], [], []
    for tr, te in tscv.split(Xc):
        pc = Pipeline([("s",StandardScaler()), ("pca",PCA(N_PCS,random_state=42)),
                       ("rcv",RidgeCV(alphas=ALPHAS))]).fit(Xc[tr], y_arr[tr])
        a  = pc.named_steps["rcv"].alpha_
        p  = Pipeline([("s",StandardScaler()), ("pca",PCA(N_PCS,random_state=42)),
                       ("r",Ridge(alpha=a))]).fit(Xc[tr], y_arr[tr])
        yt.extend(y_arr[te]); yp.extend(p.predict(Xc[te]))
        dates.extend(df.iloc[te]["date"].values)
    return np.array(yt), np.array(yp), dates


# ── Last data ─────────────────────────────────────────────────────────
df_mkt = pd.read_csv(f"{BASE}/model_ready.csv")
df_mkt["date"] = pd.to_datetime(df_mkt["date"]).dt.date
df_mkt = df_mkt.sort_values("date").reset_index(drop=True)
feat_e1 = [c for c in df_mkt.columns if c not in DROP_MKT]
for c in feat_e1 + ["ret_next"]:
    df_mkt[c] = pd.to_numeric(df_mkt[c], errors="coerce")
df_mkt = df_mkt.dropna(subset=feat_e1 + ["ret_next"]).reset_index(drop=True)

# E1a, E1b
print("E1a..."); yt_e1a, yp_e1a, d_e1a = oof_standard(df_mkt, feat_e1)
print("E1b..."); yt_e1b, yp_e1b, _    = oof_topk(df_mkt, feat_e1)

# E2a, E2b
dc = pd.read_parquet(f"{BASE}/cardiff_daily_fear_joy.parquet"); dc["date"]=pd.to_datetime(dc["date"]).dt.date
d2a = df_mkt.merge(dc[["date"]+CARDIFF], on="date", how="left")
d2a[CARDIFF] = d2a[CARDIFF].fillna(0)
d2a = d2a.dropna(subset=["ret_next"]).reset_index(drop=True)
print("E2a..."); yt_e2a, yp_e2a, _ = oof_standard(d2a, feat_e1 + CARDIFF)

da_alex = pd.read_parquet(f"{BASE}/alexandria_daily_emotions.parquet")
da_alex["date"] = pd.to_datetime(da_alex["date"]).dt.date
d2b = df_mkt.merge(da_alex[["date"]+ALEX_9], on="date", how="left")
d2b[ALEX_9] = d2b[ALEX_9].fillna(0)
d2b = d2b.dropna(subset=["ret_next"]).reset_index(drop=True)
print("E2b..."); yt_e2b, yp_e2b, _ = oof_standard(d2b, feat_e1 + ALEX_9)

# E3a, E3b
for label, emb_path in [("E3a", "E3_daily_embeddings.parquet"),
                         ("E3b", "E3b_daily_embeddings.parquet")]:
    e3 = pd.read_parquet(f"{BASE}/{emb_path}")
    e3["date"] = pd.to_datetime(e3["date"]).dt.date
    emb = [c for c in e3.columns if c.startswith("emb_")]
    d = df_mkt.merge(e3, on="date", how="inner").sort_values("date").reset_index(drop=True)
    for c in feat_e1 + emb + ["ret_next"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=feat_e1 + emb + ["ret_next"]).reset_index(drop=True)
    Xc = np.hstack([d[feat_e1].values, d[emb].values])
    y_arr = d["ret_next"].values
    print(f"{label}...")
    yt, yp, dts = oof_pca(d, Xc, y_arr)
    if label == "E3a": yt_e3a, yp_e3a, d_e3a = yt, yp, dts
    else:              yt_e3b, yp_e3b, d_e3b = yt, yp, dts

# Sjekk konsistens
print(f"\nOOF N per modell: E1a={len(yt_e1a)} E1b={len(yt_e1b)} "
      f"E2a={len(yt_e2a)} E2b={len(yt_e2b)} E3a={len(yt_e3a)} E3b={len(yt_e3b)}")
assert len(yt_e1a)==len(yt_e1b)==len(yt_e2a)==len(yt_e2b)==len(yt_e3a)==len(yt_e3b)
assert np.allclose(yt_e1a, yt_e3a) and np.allclose(yt_e1a, yt_e2a)
print("Alle y_true identiske over modeller -> sammenlignbare prediksjoner")

# Lagre OOF-prediksjoner
oof_df = pd.DataFrame({
    "date": d_e1a, "y_true": yt_e1a,
    "E1a": yp_e1a, "E1b": yp_e1b, "E2a": yp_e2a, "E2b": yp_e2b,
    "E3a": yp_e3a, "E3b": yp_e3b,
})
oof_df.to_csv(f"{OUT_DIR}/oof_predictions.csv", index=False)
print(f"Saved: {OUT_DIR}/oof_predictions.csv")


# ── Diebold-Mariano test ──────────────────────────────────────────────
def diebold_mariano(errors1, errors2):
    d = errors1**2 - errors2**2
    n = len(d)
    mean_d = np.mean(d)
    var_d  = np.var(d, ddof=1) / n
    dm_stat = mean_d / np.sqrt(var_d)
    p_value = 2 * (1 - norm.cdf(abs(dm_stat)))
    return dm_stat, p_value

y_true = yt_e1a
errors = {
    "E1a": y_true - yp_e1a,
    "E1b": y_true - yp_e1b,
    "E2a": y_true - yp_e2a,
    "E2b": y_true - yp_e2b,
    "E3a": y_true - yp_e3a,
    "E3b": y_true - yp_e3b,
}

names = list(errors.keys())
n = len(names)
p_mat   = np.full((n,n), np.nan)
dm_mat  = np.full((n,n), np.nan)
for i, m1 in enumerate(names):
    for j, m2 in enumerate(names):
        if i < j:
            dm, p = diebold_mariano(errors[m1], errors[m2])
            p_mat[i,j] = p; p_mat[j,i] = p
            dm_mat[i,j] = dm; dm_mat[j,i] = -dm

p_df  = pd.DataFrame(p_mat,  index=names, columns=names)
dm_df = pd.DataFrame(dm_mat, index=names, columns=names)

print("\n" + "="*60)
print("Diebold-Mariano p-verdier (toveis, kvadrerte feil)")
print("="*60)
print(p_df.round(3))

print("\n" + "="*60)
print("DM-statistikker  (positiv = rad-modell har høyere MSE)")
print("="*60)
print(dm_df.round(3))

# MSE-snitt for kontekst
print("\nOOF MSE per modell:")
for m in names:
    mse = np.mean(errors[m]**2)
    print(f"  {m}: {mse:.8f}")

p_df.to_csv(f"{OUT_DIR}/dm_pvalues.csv")
dm_df.to_csv(f"{OUT_DIR}/dm_statistics.csv")
print(f"\nSaved: {OUT_DIR}/dm_pvalues.csv, dm_statistics.csv")
