import pandas as pd

from finpulse.feature_engineering.transaction_features import (
    build_transaction_features,
)


def test_build_transaction_features():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002"],
            "amount": [100.50, 250.00],
            "timestamp": [
                "2025-01-06 10:30:00",
                "2025-01-07 22:15:00",
            ],
            "is_international": [True, False],
        }
    )

    features = build_transaction_features(transactions)

    assert features["transaction_hour"].tolist() == [10, 22]
    assert features["transaction_day_of_week"].tolist() == [0, 1]

    import numpy as np

    assert np.allclose(
        features["hour_sin"] ** 2 + features["hour_cos"] ** 2,
        1.0,
    )

    assert np.allclose(
        features["day_sin"] ** 2 + features["day_cos"] ** 2,
        1.0,
    )

    assert len(features) == len(transactions)
    assert "transaction_hour" not in transactions.columns
