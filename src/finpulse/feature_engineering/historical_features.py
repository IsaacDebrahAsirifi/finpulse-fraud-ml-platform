"""Historical transaction features for FinPulse."""

import numpy as np
import pandas as pd


def build_historical_features(
    transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate previous 24-hour transaction counts by card."""

    required_columns = {"txn_id", "card_id", "timestamp"}

    missing = required_columns - set(transactions.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    features = transactions.copy()

    features["timestamp"] = pd.to_datetime(
        features["timestamp"],
        errors="raise",
        utc=True,
    )

    if features["txn_id"].isna().any() or features["txn_id"].duplicated().any():
        raise ValueError("Transaction IDs must be unique and non-null")

    if features["card_id"].isna().any() or features["timestamp"].isna().any():
        raise ValueError("Card IDs and timestamps cannot be missing")

    # Preserve the original row order.
    features["_original_order"] = range(len(features))

    # Sort by card and transaction time.
    features = features.sort_values(["card_id", "timestamp", "txn_id"])

    # Find the previous distinct transaction timestamp for each card.
    previous_timestamp = features.groupby("card_id")["timestamp"].shift(1)

    features["time_since_last_txn_hours"] = (
        features["timestamp"] - previous_timestamp
    ).dt.total_seconds() / 3600

    # Initialize the feature column.
    features["txn_count_last_24h"] = 0
    features["txn_count_last_7d"] = 0

    # Process each card independently.
    for _, group in features.groupby("card_id"):
        times = pd.DatetimeIndex(group["timestamp"])

        # Calculate the beginning of each 24-hour window.
        window_start = times - np.timedelta64(24, "h")

        # Find the first transaction inside the window.
        left = times.searchsorted(window_start, side="left")

        # Find the first transaction at the current timestamp.
        right = times.searchsorted(times, side="left")

        # Count only earlier transactions.
        features.loc[group.index, "txn_count_last_24h"] = right - left

        # Calculate the beginning of each seven-day window.
        window_start_7d = times - np.timedelta64(7, "D")

        # Find the earliest transaction inside the window.
        left_7d = times.searchsorted(
            window_start_7d,
            side="left",
        )

        # Exclude transactions at the current timestamp.
        right_7d = times.searchsorted(
            times,
            side="left",
        )

        # Count previous transactions within seven days.
        features.loc[group.index, "txn_count_last_7d"] = right_7d - left_7d

    # Restore the original transaction order.
    features = features.sort_values("_original_order")

    # Remove our temporary helper column.
    features = features.drop(columns=["_original_order"])

    return features
