import pandas as pd
import pytest

from finpulse.feature_engineering.historical_features import (
    build_historical_features,
)


def test_build_historical_features():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003", "T004"],
            "card_id": ["C001", "C001", "C001", "C001"],
            "timestamp": [
                "2025-01-01 10:00:00",
                "2025-01-01 11:00:00",
                "2025-01-01 14:00:00",
                "2025-01-03 09:00:00",
            ],
        }
    )

    result = build_historical_features(transactions)

    counts = result.set_index("txn_id")["txn_count_last_24h"]

    assert counts["T001"] == 0
    assert counts["T002"] == 1
    assert counts["T003"] == 2
    assert counts["T004"] == 0
    assert "card_id" in result.columns
    assert len(result) == len(transactions)

    assert result["txn_id"].tolist() == transactions["txn_id"].tolist()

    assert "index" not in result.columns

    counts_7d = result.set_index("txn_id")["txn_count_last_7d"]

    assert counts_7d["T001"] == 0
    assert counts_7d["T002"] == 1
    assert counts_7d["T003"] == 2
    assert counts_7d["T004"] == 3

    time_gaps = result.set_index("txn_id")["time_since_last_txn_hours"]

    assert pd.isna(time_gaps["T001"])
    assert time_gaps["T002"] == pytest.approx(1.0)
    assert time_gaps["T003"] == pytest.approx(3.0)
    assert time_gaps["T004"] == pytest.approx(43.0)
