"""Ranking metrics for fraud investigation capacity."""

import pandas as pd


def evaluate_daily_top_k(
    data: pd.DataFrame,
    k: int = 100,
) -> dict:
    """Evaluate fraud detection using a daily investigation limit."""

    if k <= 0:
        raise ValueError("k must be positive")

    ranked = data.copy()

    ranked["date"] = pd.to_datetime(ranked["timestamp"], utc=True).dt.date

    ranked = ranked.sort_values(
        ["date", "fraud_score", "txn_id"],
        ascending=[True, False, True],
    )

    # Select at most K transactions per day.
    selected = ranked.groupby("date").head(k)

    # Fraud outcomes among selected transactions
    detected_fraud = selected["is_fraud"].sum()

    # Total available fraud cases
    total_fraud = ranked["is_fraud"].sum()

    # Total monetary value of fraudulent transactions
    total_fraud_value = ranked.loc[ranked["is_fraud"] == 1, "amount"].sum()

    # Monetary value of detected fraudulent transactions
    captured_fraud_value = selected.loc[selected["is_fraud"] == 1, "amount"].sum()

    return {
        "transactions_reviewed": len(selected),
        "fraud_detected": int(detected_fraud),
        "precision_at_k": detected_fraud / len(selected) if len(selected) else 0,
        "recall_at_k": detected_fraud / total_fraud if total_fraud else 0,
        "fraud_value_captured": captured_fraud_value,
        "fraud_value_capture_rate": (
            captured_fraud_value / total_fraud_value if total_fraud_value else 0
        ),
    }
