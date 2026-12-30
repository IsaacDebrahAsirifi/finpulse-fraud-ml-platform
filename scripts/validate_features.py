"""Validate engineered features against the FinPulse datasets."""

import logging

import numpy as np
import pandas as pd

from finpulse.feature_engineering.feature_pipeline import build_feature_dataset
from finpulse.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main():
    transactions = pd.read_csv("data/raw/transactions.csv.gz")

    customers = pd.read_json(
        "data/raw/customer-profiles.json.gz",
        compression="gzip",
    )

    merchants = pd.read_csv("data/raw/merchant-directory.csv.gz")

    features = build_feature_dataset(
        transactions,
        customers,
        merchants,
    )

    # Validate row count and transaction uniqueness
    assert len(features) == len(transactions)
    assert features["txn_id"].is_unique

    historical_columns = [
        "txn_count_last_24h",
        "txn_count_last_7d",
        "time_since_last_txn_hours",
    ]

    print("\nFeature engineering completed successfully!")
    print(f"Total transactions: {len(features):,}")
    print(f"Total columns: {len(features.columns)}")

    print("\nHistorical feature statistics:")
    print(features[historical_columns].describe())

    print("\nMissing values:")
    print(features.isna().sum())

    print("\nData types:")
    print(features.dtypes)

    ratio_columns = [
        "amount_to_monthly_spend_ratio",
        "amount_to_credit_limit_ratio",
    ]

    # Verify that the ratios contain valid numerical values
    assert np.isfinite(features[ratio_columns].to_numpy(dtype=float)).all()

    # A seven-day window should contain at least as many
    # previous transactions as a 24-hour window.
    assert (features["txn_count_last_7d"] >= features["txn_count_last_24h"]).all()

    print("\nAll feature validation checks passed.")


if __name__ == "__main__":
    configure_logging()
    try:
        main()
    except Exception:
        logger.exception("FinPulse feature validation failed")
        raise
