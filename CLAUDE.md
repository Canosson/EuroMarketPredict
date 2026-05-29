# CLAUDE.md — Supervised ML Project: European Stock Market Direction Prediction

## Project Overview

This project builds a supervised machine learning classification model to predict the
daily direction (UP or DOWN) of the STOXX Europe 600 index. The model is intended as a
**trading signal tool for portfolio managers** seeking to optimize entry/exit timing on
European equity positions.

---

## Business Objective

> "Given today's technical signals, is the European equity market likely to rally or
> decline tomorrow?"

**End user**: Portfolio manager with European equity exposure.
**Value proposition**: Improve win rate on directional bets and reduce false signals
versus a standard MA crossover rule.

---

## Dataset

### Source
Download data using `yfinance`. Do NOT use synthetic data.

```python
import yfinance as yf

# Primary index
stoxx = yf.download("^STOXX", start="2014-01-01", end="2024-12-31")

# Secondary indices (for validation and context)
dax   = yf.download("^GDAXI", start="2014-01-01", end="2024-12-31")
cac   = yf.download("^FCHI",  start="2014-01-01", end="2024-12-31")
ftse  = yf.download("^FTSE",  start="2014-01-01", end="2024-12-31")
sp500 = yf.download("^GSPC",  start="2014-01-01", end="2024-12-31")
```

### Granularity
Daily OHLCV (Open, High, Low, Close, Volume). ~2,500 trading days over 10 years.

### Critical: No Look-Ahead Bias
All features must be computed using only past data (rolling windows on past rows).
Never use future values in feature computation.

---

## Target Variable

```python
df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
# 1 = market closes HIGHER tomorrow (UP)
# 0 = market closes LOWER tomorrow (DOWN)
df.dropna(inplace=True)
```

---

## Train / Test Split (Time-Series Aware — CRITICAL)

Do NOT use random splitting. Respect temporal order.

```
Train: 2014-01-01 → 2022-12-31  (~2,000 trading days, 8 years)
Test:  2023-01-01 → 2024-12-31  (~500 trading days, 2 years)
```

Rationale: Model trains on historical regimes including COVID crash; tests on recent
recovery and mixed market conditions. This avoids look-ahead bias and makes for a
compelling presentation narrative.

```python
train = df[df.index < "2023-01-01"]
test  = df[df.index >= "2023-01-01"]

X_train, y_train = train[features], train["target"]
X_test,  y_test  = test[features],  test["target"]
```

---

## Feature Engineering

Compute all features on the STOXX 600 daily OHLCV data. All rolling windows must use
only past data (no `.shift()` peeking forward).

| Feature | Description | Code hint |
|---|---|---|
| `rsi_14` | 14-day Relative Strength Index | Use `pandas_ta` or manual |
| `macd` | MACD line (12/26 EMA diff) | `pandas_ta.macd()` |
| `macd_signal` | MACD signal line (9 EMA of MACD) | same |
| `ma_20` | 20-day Simple Moving Average | `.rolling(20).mean()` |
| `ma_50` | 50-day Simple Moving Average | `.rolling(50).mean()` |
| `ma_200` | 200-day Simple Moving Average | `.rolling(200).mean()` |
| `price_to_ma20` | Close / MA20 — relative price position | ratio |
| `ma50_ma200_ratio` | MA50 / MA200 — golden/death cross signal | ratio |
| `daily_return` | (Close - Open) / Open | momentum |
| `volatility_20` | 20-day rolling std dev of Close | `.rolling(20).std()` |
| `volume_ratio` | Volume / 20-day avg volume | strength of move |

Drop rows with NaN (first ~200 rows due to MA200 calculation).

---

## Baseline Model

The model must beat this rule-based technical baseline:

```python
def baseline_predict(row):
    if row["ma_50"] > row["ma_200"] and row["rsi_14"] < 70:
        return 1  # Predict UP
    else:
        return 0  # Predict DOWN

df["baseline_pred"] = df.apply(baseline_predict, axis=1)
```

Compute baseline accuracy on the TEST set only. Expected range: ~52–58%.
This is the hurdle your ML model must clear.

---

## Preprocessing Pipeline

Use `sklearn.pipeline.Pipeline` to avoid data leakage between train and test.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
```

Fit the preprocessor on X_train ONLY. Transform both X_train and X_test.
Never fit on X_test.

No OneHotEncoding needed — all features are numerical.

---

## Models to Train (Minimum 4)

| # | Model | Why |
|---|---|---|
| 1 | `LogisticRegression` | Linear baseline, interpretable coefficients |
| 2 | `RandomForestClassifier` | Non-linear, handles interactions, robust |
| 3 | `XGBClassifier` (XGBoost) | State-of-the-art for tabular data |
| 4 | `SVC` (Support Vector Classifier) | Works well with scaled features |

### Hyperparameter Tuning
Use `GridSearchCV` with `TimeSeriesSplit` (NOT KFold — respects temporal order).

```python
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)

param_grid_rf = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 10],
    "min_samples_split": [5, 10]
}

gs = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid_rf,
    cv=tscv,
    scoring="accuracy",
    n_jobs=-1
)
gs.fit(X_train_scaled, y_train)
```

Tune each model. Record best params and cross-validation accuracy for each.

---

## Evaluation Metrics

### Primary Metric: Accuracy
Percentage of correct directional predictions on test set.

### Secondary Metrics
- **Precision**: Of all predicted UP days, how many were actually UP?
- **Recall**: Of all actual UP days, how many did we catch?
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Confidence calibration — useful for position sizing

### Reporting Format
```
Model               | CV Accuracy | Test Accuracy | Precision | Recall | AUC
--------------------|-------------|---------------|-----------|--------|----
Baseline (MA cross) |     —       |    55.2%      |   ...     |  ...   |  —
Logistic Regression |    54.1%    |    54.8%      |   ...     |  ...   | ...
Random Forest       |    57.3%    |    58.1%      |   ...     |  ...   | ...
XGBoost             |    58.9%    |    59.4%      |   ...     |  ...   | ...
SVC                 |    55.7%    |    56.2%      |   ...     |  ...   | ...
```

### CRITICAL RULE
Once you select your final model and run it on test data, do NOT modify or retrain the
model. Test data is used once, at the very end.

---

## Exploratory Data Analysis (EDA)

Complete EDA before training. Minimum required:

1. **Price chart**: STOXX 600 closing price over 10 years (with MA20, MA50, MA200)
2. **Target distribution**: Count of UP vs DOWN days — is it balanced?
3. **Feature distributions**: Histograms of all 11 features
4. **Correlation heatmap**: Features vs each other and vs target
5. **Rolling volatility**: Identify high-volatility regimes (COVID 2020, etc.)
6. **Train vs test split visualization**: Vertical line on price chart showing the split

---

## Project File Structure

```
project/
│
├── CLAUDE.md                    ← this file
├── README.md                    ← GitHub readme (add after completion)
│
├── data/
│   └── stoxx_raw.csv            ← raw downloaded data
│
├── notebooks/
│   ├── 01_data_acquisition.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_evaluation.ipynb
│
├── src/
│   ├── features.py              ← feature engineering functions
│   ├── baseline.py              ← baseline rule implementation
│   └── evaluate.py              ← evaluation helper functions
│
└── outputs/
    ├── model_comparison.csv
    └── plots/
```

---

## Workflow Checklist

Work through these in strict order:

### Day 1
- [ ] Set up project folder and install dependencies
- [ ] Download STOXX 600 data (+ secondary indices) via yfinance
- [ ] Validate data: check for missing dates, splits, outliers
- [ ] Engineer all 11 features (no look-ahead bias — double-check)
- [ ] Perform EDA (6 required plots listed above)
- [ ] Define target variable
- [ ] Compute baseline accuracy on test set
- [ ] Apply train/test split (2014–2022 train, 2023–2024 test)
- [ ] Fit preprocessor on train, transform both sets

### Day 2
- [ ] Train all 4 models with GridSearchCV + TimeSeriesSplit
- [ ] Record CV accuracy for each model
- [ ] Select best model based on CV accuracy
- [ ] Predict on test set ONCE with final model
- [ ] Compute all evaluation metrics vs baseline
- [ ] Generate final comparison table
- [ ] Prepare presentation (no code in slides)

---

## Dependencies

```bash
pip install yfinance pandas numpy scikit-learn xgboost pandas_ta matplotlib seaborn
```

---

## Presentation Structure (8 minutes)

1. **Context** (1 min) — Why direction prediction matters for portfolio managers
2. **Data** (1 min) — 10 years STOXX 600, ~2,500 days, price + regime chart
3. **Baseline** (1 min) — MA crossover + RSI rule, accuracy on test set
4. **Models tested** (0.5 min) — 4 models, brief rationale for each
5. **Best model results** (1.5 min) — Test accuracy vs baseline, confusion matrix, AUC
6. **Business value** (1 min) — "Our model improves signal accuracy by X% over baseline"
7. **Limitations + future work** (1.5 min) — When it fails, regime risk, sentiment data
8. **Q&A** (0.5 min)

Key visual: STOXX price chart overlaid with baseline signals vs best model signals.
Where does the model outperform? Where does it fail? Tell that story.

---

## Important Constraints & Reminders

- **No random train/test split** — use temporal split only
- **No look-ahead bias** — all features computed from past data only
- **No test set modification** — test set is touched once, at the very end
- **No synthetic data** — real STOXX 600 market data only
- **No code in slides** — presentation is for a portfolio manager, not a developer
- **Beat the baseline** — if no model beats the baseline, that IS the finding; explain why

---

## Notes for Claude Code

- Always run feature engineering checks to confirm no NaN leakage into train/test
- Use `random_state=42` for all models for reproducibility
- Print shape of X_train, X_test after every transformation step
- Save model comparison results to `outputs/model_comparison.csv`
- Commit to GitHub after each major step with a descriptive commit message
