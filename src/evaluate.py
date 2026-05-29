import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def evaluate_model(
    model_name: str,
    y_true,
    y_pred,
    y_proba=None,
    cv_score: float | None = None,
) -> dict:
    if y_proba is not None:
        proba_1d = y_proba[:, 1] if hasattr(y_proba, "ndim") and y_proba.ndim == 2 else y_proba
        auc = round(roc_auc_score(y_true, proba_1d), 4)
    else:
        auc = None
    return {
        "model": model_name,
        "cv_score": round(cv_score, 4) if cv_score is not None else None,
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auc": auc,
    }


def build_comparison_table(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(results).set_index("model")
