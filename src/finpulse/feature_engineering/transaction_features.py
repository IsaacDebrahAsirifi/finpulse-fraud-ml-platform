"""Transaction-level feature engineering for FinPulse."""

import numpy as np
import pandas as pd


def build_transaction_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Build transaction features without modifying the source DataFrame."""

    required_columns = {
        "txn_id",
        "amount",
        "timestamp",
        "is_international",
    }

    missing_columns = required_columns - set(transactions.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    features = transactions.copy()

    features["amount"] = pd.to_numeric(
        features["amount"],
        errors="raise",
    )

    features["transaction_hour"] = pd.to_datetime(
        features["timestamp"],
        errors="raise",
    ).dt.hour

    features["transaction_day_of_week"] = pd.to_datetime(
        features["timestamp"],
        errors="raise",
    ).dt.dayofweek

    # Cyclical encoding for transaction hour
    features["hour_sin"] = np.sin(2 * np.pi * features["transaction_hour"] / 24)

    features["hour_cos"] = np.cos(2 * np.pi * features["transaction_hour"] / 24)

    # Cyclical encoding for day of week
    features["day_sin"] = np.sin(2 * np.pi * features["transaction_day_of_week"] / 7)

    features["day_cos"] = np.cos(2 * np.pi * features["transaction_day_of_week"] / 7)

    return features
