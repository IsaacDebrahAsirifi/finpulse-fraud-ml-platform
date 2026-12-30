"""Feature engineering pipeline for FinPulse."""

import logging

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

logger = logging.getLogger(__name__)


def build_feature_dataset(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    merchants: pd.DataFrame,
) -> pd.DataFrame:
    """Combine transaction, historical, customer, and merchant features."""

    logger.info(
        "Starting feature engineering for %d transactions",
        len(transactions),
    )

    # Step 1: Transaction features
    logger.info("Building transaction features")
    features = build_transaction_features(transactions)

    # Step 2: Historical features
    logger.info("Building historical features")
    features = build_historical_features(features)

    # Step 3: Customer and merchant enrichment
    logger.info("Building customer and merchant features")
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

    logger.info(
        "Feature engineering completed: %d rows, %d columns",
        len(features),
        len(features.columns),
    )

    return features
