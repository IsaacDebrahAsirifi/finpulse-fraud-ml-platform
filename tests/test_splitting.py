import pandas as pd

from finpulse.modeling.splitting import chronological_split


def test_chronological_split():
    modeling_data = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003", "T004"],
            "timestamp": [
                "2025-01-15",
                "2025-04-30",
                "2025-05-15",
                "2025-06-15",
            ],
            "is_fraud": [1, 0, 1, 0],
        }
    )

    train, validation, test = chronological_split(modeling_data)

    assert train["txn_id"].tolist() == ["T001", "T002"]
    assert validation["txn_id"].tolist() == ["T003"]
    assert test["txn_id"].tolist() == ["T004"]
