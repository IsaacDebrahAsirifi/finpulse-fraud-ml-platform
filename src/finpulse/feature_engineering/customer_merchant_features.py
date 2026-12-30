"""Customer and merchant feature engineering for FinPulse."""

import pandas as pd


def build_customer_merchant_features(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    merchants: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich transactions with customer and merchant attributes."""

    customer_columns = [
        "card_id",
        "account_age_months",
        "avg_monthly_spend",
        "credit_limit",
    ]

    merchant_columns = [
        "merchant_id",
        "risk_score",
        "category",
    ]

    features = transactions.copy()

    # Join customer information
    features = features.merge(
        customers[customer_columns],
        on="card_id",
        how="left",
        validate="many_to_one",
    )

    # Join merchant information
    features = features.merge(
        merchants[merchant_columns],
        on="merchant_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_merchant"),
    )

    # Create spending-related features
    features["amount_to_monthly_spend_ratio"] = (
        features["amount"] / features["avg_monthly_spend"]
    )

    features["amount_to_credit_limit_ratio"] = (
        features["amount"] / features["credit_limit"]
    )

    return features
