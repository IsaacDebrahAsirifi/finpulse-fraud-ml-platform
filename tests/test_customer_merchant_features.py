import pandas as pd
import pytest

from finpulse.feature_engineering.customer_merchant_features import (
    build_customer_merchant_features,
)


def test_build_customer_merchant_features():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002"],
            "card_id": ["C001", "C002"],
            "merchant_id": ["M001", "M002"],
            "amount": [500.0, 100.0],
        }
    )

    customers = pd.DataFrame(
        {
            "card_id": ["C001", "C002"],
            "account_age_months": [24, 12],
            "avg_monthly_spend": [2000.0, 500.0],
            "credit_limit": [5000.0, 1000.0],
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002"],
            "risk_score": [8, 3],
            "category": ["electronics", "grocery"],
        }
    )

    features = build_customer_merchant_features(
        transactions,
        customers,
        merchants,
    )

    assert len(features) == 2

    assert features["risk_score"].tolist() == [8, 3]

    assert features["amount_to_monthly_spend_ratio"].tolist() == pytest.approx(
        [0.25, 0.20]
    )

    assert features["amount_to_credit_limit_ratio"].tolist() == pytest.approx(
        [0.10, 0.10]
    )

    # Original transactions should remain unchanged.
    assert "risk_score" not in transactions.columns
