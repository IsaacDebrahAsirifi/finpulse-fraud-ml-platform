import pandas as pd
import pytest

from finpulse.modeling.dataset import build_modeling_dataset


def test_build_modeling_dataset():
    features = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003"],
            "amount": [100.0, 200.0, 300.0],
            "txn_count_last_24h": [0, 2, 1],
        }
    )

    labeled_transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003"],
            "is_fraud": pd.Series([1, 0, pd.NA], dtype="Int64"),
        }
    )

    result = build_modeling_dataset(
        features,
        labeled_transactions,
    )

    assert len(result) == 3
    assert result["txn_id"].is_unique

    assert result.loc[0, "is_fraud"] == 1
    assert result.loc[1, "is_fraud"] == 0
    assert pd.isna(result.loc[2, "is_fraud"])

    assert "txn_count_last_24h" in result.columns


def test_build_modeling_dataset_rejects_duplicate_ids():
    features = pd.DataFrame(
        {
            "txn_id": ["T001", "T001"],
            "amount": [100.0, 200.0],
        }
    )

    labeled_transactions = pd.DataFrame(
        {
            "txn_id": ["T001"],
            "is_fraud": [1],
        }
    )

    with pytest.raises(
        ValueError,
        match="Feature transaction IDs must be unique",
    ):
        build_modeling_dataset(features, labeled_transactions)
