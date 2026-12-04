# Does the Web Move a Small Market?
### Norwegian News, OBX Returns, and the Evaluation of Weak Predictive Signals

Reproducibility materials for the paper submitted to the 19th ACM Web Science Conference (WebSci '27), Singapore, May 25–28, 2027.

---

## What this repository contains

| Folder | Contents |
|---|---|
| `data/` | Feature datasets used in all experiments |
| `scripts/` | Scripts to reproduce all experiments and analyses |
| `output/csv/` | All numerical results referenced in the paper (fold-level and summary) |

**Note:** Raw article text cannot be redistributed due to publisher licensing. The data folder contains all derived features (market data, sentiment scores, emotion scores, sentence embeddings) needed to reproduce the results.

---

## Data

| File | Description | Rows |
|---|---|---|
| `data/model_ready.csv` | 56-feature structured baseline (market variables + news metadata) | 514 trading days |
| `data/cardiff_daily_fear_joy.parquet` | Daily Cardiff NLP features — fear_mean, fear_max, joy_minus_fear, and 10 additional outputs | 514 days |
| `data/alexandria_daily_emotions.parquet` | Daily Alexandria Institute emotion scores (9 features) | 514 days |
| `data/E3_daily_embeddings.parquet` | Daily mean-pooled MiniLM sentence embeddings | 514 days |
| `data/E3b_daily_embeddings.parquet` | Daily mean-pooled NB-SBERT sentence embeddings | 514 days |

---

## Scripts

| Script | What it does |
|---|---|
| `scripts/run_all_experiments.py` | Runs all 7 configurations (E0–E3b) with walk-forward cross-validation |
| `scripts/run_e2a_intraday.py` | Runs the intraday sensitivity analysis (morning vs. afternoon articles) |
| `scripts/ols_sensitivity.py` | OLS sensitivity analysis for E1 (structured baseline) |
| `scripts/ols_e2_sensitivity.py` | OLS sensitivity analysis for E2a and E2b |
| `scripts/run_diebold_mariano.py` | Pairwise Diebold–Mariano tests on squared forecast errors |

---

## Output

`output/csv/` contains the numerical results for every table in the paper:

- `all_experiments_summary.csv` — out-of-fold metrics for all configurations (Table 2)
- `all_experiments_folds.csv` — fold-level metrics for all configurations
- `oof_predictions.csv` — out-of-fold predictions for all configurations
- `dm_pvalues.csv` / `dm_statistics.csv` — Diebold–Mariano test results (Table 7)
- `E1a_folds.csv`, `E2a_folds.csv`, … — per-experiment fold results
- `e1_k5.csv` … `e2b_k15.csv` — OLS sensitivity analysis results (Table 6)

---

## How to reproduce

```bash
pip install -r requirements.txt
python scripts/run_all_experiments.py
python scripts/run_diebold_mariano.py
python scripts/ols_sensitivity.py
python scripts/ols_e2_sensitivity.py
python scripts/run_e2a_intraday.py
```

**Note:** Scripts reference local data paths. Update the `BASE` variable at the top of each script to point to your local `data/` folder before running.

---

## Models used

- **Sentiment:** `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **Emotion:** `alexandrainst/da-emotion-classification-base`
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Norwegian embeddings:** `NbAiLab/nb-sbert-base`
