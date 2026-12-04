"""
ols_e2_sensitivity.py  (E2a and E2b)
--------------------------------------
E2a feature pool : 56 E1 features  +  all Cardiff parquet cols except
                   {date, n_texts}  (13 emotion/sentiment features)
                   Total: 69 features

E2b feature pool : 56 E1 features  +  9 Alexandria _mean features
                   (the same set used in E2b_alexandria_ridge.ipynb)
                   Total: 65 features

Ranking: single Ridge on full dataset (RidgeCV for alpha selection)
OLS    : top K features (standardised), K ∈ {5, 10, 15}

Output: ./ols_output/csv/e2a_k{k}.csv  and  e2b_k{k}.csv
"""

import numpy as np
import pandas as pd
import os
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

# ── Config ────────────────────────────────────────────────────────────
BASE    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "csv")
os.makedirs(OUT_DIR, exist_ok=True)

ALPHAS   = np.logspace(-4, 4, 25)
K_VALUES = [5, 10, 15]
DROP_MKT = {"date", "ret_next", "Direction_Label", "ret"}

# 9 Alexandria features used in E2b_alexandria_ridge.ipynb
ALEX_9 = [
    "fear_mean", "joy_mean", "anger_mean", "anticipation_mean",
    "valence_mean", "threat_mean", "joy_minus_fear_mean",
    "sadness_mean", "entropy_mean",
]


def run_experiment(df, feature_cols, y_arr, prefix):
    """Full-data Ridge ranking → OLS top K → save CSV + print summary."""
    print(f"\n{prefix.upper()}  N={len(df)}, features={len(feature_cols)}")

    sc    = StandardScaler()
    ridge = RidgeCV(alphas=ALPHAS).fit(sc.fit_transform(df[feature_cols].values), y_arr)
    ranking = (
        pd.Series(np.abs(ridge.coef_), index=feature_cols)
        .sort_values(ascending=False)
        .index.tolist()
    )
    print(f"    Ridge alpha={ridge.alpha_:.0f}  top-5: {ranking[:5]}")

    for k in K_VALUES:
        top_k  = ranking[:k]
        sc_ols = StandardScaler()
        model  = sm.OLS(y_arr, sm.add_constant(sc_ols.fit_transform(df[top_k].values))).fit()

        rows = []
        for i, feat in enumerate(top_k):
            p = model.pvalues[i + 1]
            rows.append({
                "feature": feat, "rank": i + 1,
                "coef": model.params[i + 1], "se": model.bse[i + 1],
                "t":    model.tvalues[i + 1], "p": p,
                "sig":  "*" if p < 0.05 else "",
            })

        out_df = pd.DataFrame(rows)
        out_df["r2"]     = model.rsquared
        out_df["f_pval"] = model.f_pvalue
        out_df["n"]      = int(model.nobs)
        out_df["sig"]    = out_df["sig"].fillna("")
        out_df.to_csv(os.path.join(OUT_DIR, f"{prefix}_k{k}.csv"), index=False)

        sig_n   = (out_df["sig"] == "*").sum()
        min_row = out_df.loc[out_df["p"].idxmin()]
        print(f"  {prefix.upper()} K={k:2d}  R²={model.rsquared:.3f}  F_p={model.f_pvalue:.3f}"
              f"  sig={sig_n}  min_p={min_row['p']:.3f}({min_row['feature']})")


# ── Load base market data (56 features) ──────────────────────────────
df_mkt = pd.read_csv(os.path.join(BASE, "model_ready.csv"))
df_mkt["date"] = pd.to_datetime(df_mkt["date"]).dt.date
feat_e1 = [c for c in df_mkt.columns if c not in DROP_MKT]
print(f"E1 base pool: {len(feat_e1)} features (ret removed)")


# ── E2a: 56 + 13 Cardiff features (excl. n_texts) ────────────────────
df_cardiff = pd.read_parquet(os.path.join(BASE, "cardiff_daily_fear_joy.parquet"))
df_cardiff["date"] = pd.to_datetime(df_cardiff["date"]).dt.date

# All Cardiff columns except date and n_texts
cardiff_feat = [c for c in df_cardiff.columns if c not in {"date", "n_texts"}]

df_e2a = df_mkt.merge(df_cardiff, on="date", how="left")
all_cardiff = [c for c in df_cardiff.columns if c != "date"]
df_e2a[all_cardiff] = df_e2a[all_cardiff].fillna(0)
df_e2a = df_e2a.dropna(subset=["ret_next"]).copy()

feat_e2a = feat_e1 + cardiff_feat
for c in feat_e2a + ["ret_next"]:
    df_e2a[c] = pd.to_numeric(df_e2a[c], errors="coerce")
df_e2a = df_e2a.dropna(subset=feat_e2a + ["ret_next"]).reset_index(drop=True)
y_e2a  = df_e2a["ret_next"].values

print(f"\nCardiff features added ({len(cardiff_feat)}): {cardiff_feat}")
run_experiment(df_e2a, feat_e2a, y_e2a, "e2a")


# ── E2b: 56 + 9 Alexandria _mean features ────────────────────────────
df_alex = pd.read_parquet(os.path.join(BASE, "alexandria_daily_emotions.parquet"))
df_alex["date"] = pd.to_datetime(df_alex["date"]).dt.date

df_e2b = df_mkt.merge(df_alex, on="date", how="left")
df_e2b[ALEX_9] = df_e2b[ALEX_9].fillna(0)
df_e2b = df_e2b.dropna(subset=["ret_next"]).copy()

feat_e2b = feat_e1 + ALEX_9
for c in feat_e2b + ["ret_next"]:
    df_e2b[c] = pd.to_numeric(df_e2b[c], errors="coerce")
df_e2b = df_e2b.dropna(subset=feat_e2b + ["ret_next"]).reset_index(drop=True)
y_e2b  = df_e2b["ret_next"].values

print(f"\nAlexandria features added ({len(ALEX_9)}): {ALEX_9}")
run_experiment(df_e2b, feat_e2b, y_e2b, "e2b")

print("\nSaved e2a_k5/10/15.csv  and  e2b_k5/10/15.csv")
