# European Stock Market Direction Prediction

Supervised machine learning model that predicts the daily direction (**UP / DOWN**) of the STOXX Europe 600 index. Built as a trading signal tool for portfolio managers seeking to improve entry/exit timing on European equity positions.

![Price chart slide](slide1.png)

---

## Results

| Model | Test Accuracy | Precision | AUC |
|---|---|---|---|
| Baseline (MA crossover) | 50.8% | 52.5% | — |
| Logistic Regression | 53.8% | 53.6% | 52.5% |
| XGBoost | 53.2% | 55.1% | **53.7%** |
| **Random Forest** ✓ | **55.0%** | **55.5%** | 52.7% |

**Winner:** Random Forest — best test accuracy and precision (+4.2 pp over baseline, fewer false signals).  
**Runner-up:** XGBoost — best AUC, used for probability-weighted position sizing.

---

## How to Use the Signal

![Position sizing slide](slide5.png)

The model outputs a probability (0–1). Rather than a binary on/off switch, it drives position sizing:

| Probability | Action |
|---|---|
| p > 0.60 | Overweight — high confidence UP |
| 0.50 < p ≤ 0.60 | Hold |
| 0.40 ≤ p ≤ 0.50 | Underweight |
| p < 0.40 | Hedge — high confidence DOWN |

---

## Dataset

- **Index:** STOXX Europe 600 (`^STOXX`) via `yfinance`
- **Period:** January 2014 – December 2024 (~2,500 trading days)
- **Split:** Train 2014–2022 · Test 2023–2024 (time-series aware, no look-ahead bias)
- **Features:** 8 technical indicators — RSI, MACD, moving average ratios, volatility, volume

---

## Run the App

```bash
git clone https://github.com/Canosson/EuropeanSMDP_STOXX600
cd EuropeanSMDP_STOXX600
python -m venv .venv && source .venv/bin/activate
pip install dash plotly pandas numpy scikit-learn xgboost joblib
python app.py
```

Open **http://127.0.0.1:8050** — navigate with arrow keys or Prev / Next.

---

## Stack

`Python` · `scikit-learn` · `XGBoost` · `pandas` · `Dash` · `Plotly`
