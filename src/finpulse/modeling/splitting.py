"""Chronological dataset splitting for FinPulse."""

import pandas as pd


def chronological_split(
    modeling_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split observed labeled transactions chronologically."""

    required_columns = {"timestamp", "is_fraud"}

    missing = required_columns - set(modeling_data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = modeling_data.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        utc=True,
        errors="raise",
    )

    # Only use transactions with observed investigation outcomes.
    data = data.dropna(subset=["is_fraud"])

    train = data[data["timestamp"] < "2025-05-01"].copy()

    validation = data[
        (data["timestamp"] >= "2025-05-01") & (data["timestamp"] < "2025-06-01")
    ].copy()

    test = data[
        (data["timestamp"] >= "2025-06-01") & (data["timestamp"] < "2025-07-01")
    ].copy()

    return train, validation, test
