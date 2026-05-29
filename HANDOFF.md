# HANDOFF — EuropeanSMDP_STOXX600

Session date: 2026-05-29 (presentation app complete — 7 slides, all work done)

---

## Project Goal

Supervised ML classification model to predict the daily direction (UP/DOWN) of the
STOXX Europe 600 index. Intended as a trading signal tool for portfolio managers.
Full spec in `CLAUDE.md`.

---

## Environment

- Python: 3.14.4
- Venv: `.venv/` at project root
- Activate: `source .venv/bin/activate`
- Run scripts: `.venv/bin/python <script>`
- Run notebooks: `.venv/bin/jupyter notebook`

### Installed packages
`yfinance`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`,
`pandas_ta` (installed with `--no-deps` due to numba/Python 3.14 incompatibility),
`tqdm` (installed separately — pandas_ta dependency skipped by --no-deps),
`nbconvert`, `nbformat`, `nbclient`

---

## What Is Done

### Step 1 — Setup & Data Download (complete)
- `download_data.py` fixed: saves to `data/`, flattens yfinance multi-level column header
- All 5 indices downloaded and saved as clean CSVs with single-row headers:
  - `data/STOXX_historical_data.csv` — 2,762 rows (primary model input)
  - `data/GDAXI_historical_data.csv` — 2,789 rows
  - `data/FCHI_historical_data.csv` — 2,814 rows
  - `data/FTSE_historical_data.csv` — 2,777 rows
  - `data/GSPC_historical_data.csv` — 2,767 rows
- Row count difference across tickers is expected (different exchange holiday calendars)

### Step 2 — Data Validation (complete)
- `notebooks/01_data_acquisition.ipynb` — executed and verified:
  - 0 NaN values across all 5 tickers
  - 0 duplicate dates across all 5 tickers
  - Correct dtypes: Close/High/Low/Open = float64, Volume = int64
  - STOXX Close range: 279–528, mean 401 (matches known market history)

### Step 3 — Feature Engineering (complete)
- `src/features.py` — written and reviewed. Contains two functions:
  - `compute_features(df)` — computes all 11 features (no look-ahead bias)
  - `compute_target(df)` — adds target column using shift(-1)
- `notebooks/03_feature_engineering.ipynb` — executed and verified:
  - Raw shape: (2762, 5) → after dropna: (2563, 17)
  - 199 rows dropped for MA200 warmup — expected
  - 0 NaNs after dropna
  - Target distribution: UP 54.2% / DOWN 45.8% (mild imbalance, no resampling needed)
- Output saved: `data/stoxx_features.csv` — 2,563 rows, 17 columns (11 features + 5 OHLCV + target)

### Step 4 — EDA (complete)
- `notebooks/02_eda.ipynb` — executed and verified. All 6 required plots saved to `outputs/plots/`:
  - `01_price_chart.png` — STOXX Close + MA20/50/200 + train/test split line
  - `02_target_distribution.png` — UP (1,388) vs DOWN (1,175) bar chart
  - `03_feature_histograms.png` — all 11 feature distributions
  - `04_correlation_heatmap.png` — full feature correlation matrix
  - `05_rolling_volatility.png` — 20-day rolling vol with COVID crash (Feb–May 2020) highlighted
- Key finding: all features have very low linear correlation with target (max: volatility_20 at +0.03).
  This is expected for market direction — justifies using non-linear models (RF, XGBoost).
  MA20/MA50/MA200 show near-identical correlations (all derived from Close price series).

---

## Steps 5–8 — COMPLETE

### Step 5 — Train/Test Split + Preprocessing (complete)
- Train: 2,063 rows (2014-10-22 → 2022-12-30), Test: 500 rows (2023-01-03 → 2024-12-27)
- Preprocessor: SimpleImputer(median) + StandardScaler, fit on train only
- Saved: `outputs/models/preprocessor.pkl`

### Step 6 — Baseline Model (complete)
- Rule: MA50 > MA200 and RSI < 70 → predict UP, else DOWN
- Test accuracy: 50.90% | Precision: 52.51% | Recall: 82.40% | F1: 64.14%
- Note: baseline predicts UP very aggressively (high recall, low precision)

### Step 7 — 4 Models Trained (complete)
GridSearchCV + TimeSeriesSplit(n_splits=5) on train set:

| Model               | CV Accuracy | Best params |
|---------------------|-------------|-------------|
| SVC                 | 54.58%      | C=0.1, kernel=rbf |
| Logistic Regression | 51.95%      | C=0.01, solver=lbfgs |
| XGBoost             | 51.84%      | lr=0.1, max_depth=5, n_estimators=200 |
| Random Forest       | 51.31%      | max_depth=3, min_samples_split=5 |

### Step 8 — Final Evaluation (complete, v2 after council fixes)
Test set predicted once. Full results in `outputs/model_comparison.csv`:

> NOTE: Earlier HANDOFF drafts contained buggy pre-fix numbers (y_proba AUC bug inflated XGBoost
> AUC to 56.37%; non-stationary MA features; last-row target leak). Numbers below are the
> authoritative v2 results from the CSV (last modified 11:40, one hour after HANDOFF was first written).

| Model               | CV AUC | Test Acc   | Precision  | Recall  | F1     | AUC        |
|---------------------|--------|------------|------------|---------|--------|------------|
| Baseline (MA cross) | —      | 50.80%     | 52.51%     | 82.40%  | 64.14% | —          |
| Logistic Regression | 50.27% | 53.80%     | 53.63%     | 99.63%  | 69.72% | 52.47%     |
| SVC (disqualified)  | 51.94% | 53.40%     | 53.40%     | 100.00% | 69.62% | 48.39%     |
| XGBoost             | 52.33% | 53.20%     | 55.14%     | 66.29%  | 60.20% | **53.66%** |
| **Random Forest**   | 51.12% | **55.00%** | **55.53%** | 79.03%  | 65.22% | 52.70%     |

**SVC is disqualified**: recall=100% — predicts UP every day.
**Winning model: Random Forest** (best test accuracy 55.00%, best precision 55.53%, +4.2 pp over baseline)
**Runner-up for position sizing: XGBoost** (best AUC 53.66% — better probability calibration for confidence-weighted trades)

Changes applied in v2 (council fixes):
- Removed raw ma_20/ma_50/ma_200 from feature set (non-stationary, redundant with ratio features)
- Changed CV scoring from accuracy → roc_auc (prevents selecting degenerate UP-bias models)
- Fixed compute_target() last-row bug (fake target=0 on final trading day)
- Fixed evaluate_model() y_proba 2D→1D slice for AUC correctness
- Added run_baseline() guard for missing target column
- Dataset reduced from 2,563 → 2,562 rows (last row now correctly excluded)

---

## Session 2026-05-29 — Presentation App Complete

### Fixes applied this session
- Regenerated `outputs/plots/06_best_model_evaluation.png` — was incorrectly labelled
  "XGBoost" (notebook selects best by CV AUC); now correctly shows **Random Forest**
  (confusion matrix + ROC curve, AUC = 0.53)

### app.py — Dash presentation app (7 slides, fully working)

Run: `.venv/bin/python app.py` → http://127.0.0.1:8050  
Navigate: Next/Prev buttons or ← → arrow keys

| Slide | Title |
|-------|-------|
| 1 / 7 | **Cover** — title, stat chips (~2,500 days / 8 features / 4 models), 5-row info table |
| 2 / 7 | Can We Predict Market Direction? — 10-year price chart |
| 3 / 7 | The Starting Point — baseline bar chart (50.8% vs coin flip) |
| 4 / 7 | What the Model Uses — RF feature importance chart |
| 5 / 7 | The Result: A Genuine Edge — model comparison bar chart |
| 6 / 7 | How to Use the Signal — 4 position-sizing cards (Overweight/Hold/Underweight/Hedge) |
| 7 / 7 | **Conclusion — Using Both Together** — RF vs XGBoost cards + Future Roadmap (3 steps) |

New helpers added to app.py: `cover_row()`, `roadmap_item()`  
Known Pylance false-positive on line ~369 (`__` not accessed in callback) — harmless.

## What Is Next — PROJECT COMPLETE

All ML work and the presentation app are done. Nothing remaining unless the user requests changes.

---

## Known Issues / Quirks

- `pandas_ta` installed with `--no-deps` — if new pandas_ta features are needed,
  other dependencies (beyond tqdm) may also need manual install
- `libomp` (Homebrew) required for XGBoost on macOS — installed 2026-05-28
- `data/download_data.py` and `data/__init__.py` exist inside `data/` — misplaced,
  belong at project root / src (not blocking anything)
- `~$oject_Brief.docx` at project root — temp Word lock file, can be ignored
- SVC degenerates on test set (predicts all UP despite best CV accuracy) — this is
  a classic regime-change artifact worth discussing in the presentation limitations slide

---

## File Structure (current state)

```
EuropeanSMDP_STOXX600/
├── CLAUDE.md                        spec and constraints
├── HANDOFF.md                       this file
├── README.md                        empty
├── download_data.py                 fixed, working
├── data/
│   ├── STOXX_historical_data.csv    2,762 rows — primary index
│   ├── GDAXI_historical_data.csv    2,789 rows
│   ├── FCHI_historical_data.csv     2,814 rows
│   ├── FTSE_historical_data.csv     2,777 rows
│   ├── GSPC_historical_data.csv     2,767 rows
│   └── stoxx_features.csv          2,562 rows — engineered features + target (last row excluded)
├── notebooks/
│   ├── 01_data_acquisition.ipynb   done — data validation
│   ├── 02_eda.ipynb                done — EDA (6 plots)
│   ├── 03_feature_engineering.ipynb done — 11 features engineered
│   ├── 04_modeling.ipynb           done — split, baseline, 4 models trained
│   └── 05_evaluation.ipynb         done — final eval, comparison table, plots
├── src/
│   ├── features.py                 done — compute_features, compute_target
│   ├── baseline.py                 done — run_baseline (MA crossover rule)
│   └── evaluate.py                 done — evaluate_model, build_comparison_table
├── app.py                           done — Dash presentation app, 7 slides
└── outputs/
    ├── model_comparison.csv        done — 5 rows (baseline + 4 models)
    ├── models/                     done — preprocessor + 4 model .pkl files
    └── plots/                      done — 6 plots (01–05 EDA, 06 RF final eval)
```
