"""Feature engineering pipeline for FinPulse."""

import pandas as pd

from finpulse.feature_engineering.customer_merchant_features import (
    build_customer_merchant_features,
)
from finpulse.feature_engineering.historical_features import (
    build_historical_features,
)
from finpulse.feature_engineering.transaction_features import (
    build_transaction_features,
)


def build_feature_dataset(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    merchants: pd.DataFrame,
) -> pd.DataFrame:
    """Combine transaction, historical, customer, and merchant features."""

    # Step 1: Transaction features
    features = build_transaction_features(transactions)

    # Step 2: Historical features
    features = build_historical_features(features)

    # Step 3: Customer and merchant enrichment
    features = build_customer_merchant_features(
        features,
        customers,
        merchants,
    )

    # Step 4: Validate the resulting dataset
    if len(features) != len(transactions):
        raise ValueError("Feature engineering changed the transaction count")

    if not features["txn_id"].is_unique:
        raise ValueError("Feature dataset contains duplicate transaction IDs")

    return features
