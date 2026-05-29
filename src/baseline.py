import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def baseline_predict(row: pd.Series) -> int:
    if row["ma_50"] > row["ma_200"] and row["rsi_14"] < 70:
        return 1
    return 0


def run_baseline(df: pd.DataFrame) -> dict:
    if "target" not in df.columns:
        raise ValueError("DataFrame passed to run_baseline() is missing 'target'. Call compute_target() first.")
    preds = df.apply(baseline_predict, axis=1)
    y_true = df["target"]
    return {
        "model": "Baseline (MA cross)",
        "cv_score": None,
        "test_accuracy": round(accuracy_score(y_true, preds), 4),
        "precision": round(precision_score(y_true, preds, zero_division=0), 4),
        "recall": round(recall_score(y_true, preds, zero_division=0), 4),
        "f1": round(f1_score(y_true, preds, zero_division=0), 4),
        "auc": None,
    }
