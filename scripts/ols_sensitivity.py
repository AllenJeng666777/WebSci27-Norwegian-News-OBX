"""
ols_sensitivity.py  (E1)
------------------------
Feature pool : all columns of model_ready.csv EXCEPT
               {date, ret_next, Direction_Label, ret}   → 56 features
Ranking      : single Ridge fitted on the full dataset (RidgeCV for alpha)
OLS          : top K features (standardised), K ∈ {5, 10, 15}

Output: ./ols_output/csv/e1_k{k}.csv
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
DROP     = {"date", "ret_next", "Direction_Label", "ret"}   # ret = exact duplicate of Daily_Return

# ── Load ─────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(BASE, "model_ready.csv"))
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

feature_cols = [c for c in df.columns if c not in DROP]
for c in feature_cols + ["ret_next"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=feature_cols + ["ret_next"]).copy()

X_arr = df[feature_cols].values
y_arr = df["ret_next"].values
print(f"E1  N={len(df)}, features={len(feature_cols)}")   # expect 56

# ── Full-data Ridge ranking ───────────────────────────────────────────
scaler  = StandardScaler()
ridge   = RidgeCV(alphas=ALPHAS).fit(scaler.fit_transform(X_arr), y_arr)
ranking = (
    pd.Series(np.abs(ridge.coef_), index=feature_cols)
    .sort_values(ascending=False)
    .index.tolist()
)
print(f"    Ridge alpha={ridge.alpha_:.0f}  top-5: {ranking[:5]}")

# ── OLS per K ─────────────────────────────────────────────────────────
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
    out_df.to_csv(os.path.join(OUT_DIR, f"e1_k{k}.csv"), index=False)

    sig_n    = (out_df["sig"] == "*").sum()
    min_row  = out_df.loc[out_df["p"].idxmin()]
    print(f"  E1 K={k:2d}  R²={model.rsquared:.3f}  F_p={model.f_pvalue:.3f}"
          f"  sig={sig_n}  min_p={min_row['p']:.3f}({min_row['feature']})")

print("Saved e1_k5/10/15.csv")
