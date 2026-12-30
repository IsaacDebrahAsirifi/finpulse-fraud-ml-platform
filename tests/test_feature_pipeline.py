import pandas as pd

from finpulse.feature_engineering.feature_pipeline import (
    build_feature_dataset,
)


def test_build_feature_dataset():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003"],
            "card_id": ["C001", "C001", "C002"],
            "merchant_id": ["M001", "M002", "M001"],
            "amount": [100.0, 200.0, 300.0],
            "timestamp": [
                "2025-01-01 10:00:00",
                "2025-01-01 12:00:00",
                "2025-01-02 09:00:00",
            ],
            "is_international": [False, True, False],
        }
    )

    customers = pd.DataFrame(
        {
            "card_id": ["C001", "C002"],
            "account_age_months": [24, 12],
            "avg_monthly_spend": [1000.0, 2000.0],
            "credit_limit": [5000.0, 10000.0],
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002"],
            "risk_score": [3, 8],
            "category": ["grocery", "electronics"],
        }
    )

    features = build_feature_dataset(
        transactions,
        customers,
        merchants,
    )

    assert len(features) == 3
    assert features["txn_id"].is_unique

    assert "transaction_hour" in features.columns
    assert "txn_count_last_24h" in features.columns
    assert "txn_count_last_7d" in features.columns
    assert "time_since_last_txn_hours" in features.columns
    assert "amount_to_monthly_spend_ratio" in features.columns

    counts = features.set_index("txn_id")["txn_count_last_24h"]

    assert counts["T001"] == 0
    assert counts["T002"] == 1
    assert counts["T003"] == 0

    assert features.set_index("txn_id").loc["T002", "risk_score"] == 8
