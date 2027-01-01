"""Unit tests for fraud investigation ranking metrics."""

import pandas as pd
import pytest

from finpulse.modeling.ranking import evaluate_daily_top_k


@pytest.fixture
def sample_transactions():
    """Create a small dataset with known fraud outcomes."""

    return pd.DataFrame(
        {
            "txn_id": [
                "T001",
                "T002",
                "T003",
                "T004",
                "T005",
                "T006",
            ],
            "timestamp": [
                "2025-05-01 10:00:00",
                "2025-05-01 11:00:00",
                "2025-05-01 12:00:00",
                "2025-05-02 09:00:00",
                "2025-05-02 10:00:00",
                "2025-05-02 11:00:00",
            ],
            "fraud_score": [
                0.95,
                0.80,
                0.20,
                0.90,
                0.70,
                0.10,
            ],
            "is_fraud": [
                1,
                0,
                1,
                0,
                1,
                0,
            ],
            "amount": [
                1000.0,
                200.0,
                500.0,
                300.0,
                2000.0,
                100.0,
            ],
        }
    )


def test_evaluate_daily_top_k(sample_transactions):
    """Verify daily Top-K ranking and fraud metrics."""

    results = evaluate_daily_top_k(
        sample_transactions,
        k=2,
    )

    # Two transactions per day for two days.
    assert results["transactions_reviewed"] == 4

    # Selected: T001, T002, T004, T005.
    # Fraudulent selected: T001 and T005.
    assert results["fraud_detected"] == 2

    # 2 fraudulent transactions out of 4 selected.
    assert results["precision_at_k"] == pytest.approx(0.5)

    # 3 fraudulent transactions exist in the dataset.
    assert results["recall_at_k"] == pytest.approx(2 / 3)

    # Captured fraud value: 1000 + 2000 = 3000.
    assert results["fraud_value_captured"] == pytest.approx(3000.0)

    # Total fraud value: 1000 + 500 + 2000 = 3500.
    assert results["fraud_value_capture_rate"] == pytest.approx(3000 / 3500)


def test_evaluate_daily_top_k_rejects_invalid_k(sample_transactions):
    """K must be a positive integer."""

    with pytest.raises(ValueError, match="k must be positive"):
        evaluate_daily_top_k(sample_transactions, k=0)


def test_evaluate_daily_top_k_handles_large_k(sample_transactions):
    """When K exceeds daily transactions, select all available records."""

    results = evaluate_daily_top_k(
        sample_transactions,
        k=100,
    )

    assert results["transactions_reviewed"] == 6
    assert results["fraud_detected"] == 3
    assert results["precision_at_k"] == pytest.approx(0.5)
    assert results["recall_at_k"] == pytest.approx(1.0)
    assert results["fraud_value_capture_rate"] == pytest.approx(1.0)


def test_evaluate_daily_top_k_rejects_negative_k(sample_transactions):
    """Negative investigation capacity should be rejected."""

    with pytest.raises(ValueError, match="k must be positive"):
        evaluate_daily_top_k(sample_transactions, k=-1)


def test_evaluate_daily_top_k_breaks_ties_by_transaction_id():
    """Equal fraud scores should be ranked by ascending transaction ID."""

    data = pd.DataFrame(
        {
            "txn_id": ["T002", "T001"],
            "timestamp": [
                "2025-05-01 10:00:00",
                "2025-05-01 11:00:00",
            ],
            "fraud_score": [0.90, 0.90],
            "is_fraud": [0, 1],
            "amount": [100.0, 500.0],
        }
    )

    results = evaluate_daily_top_k(data, k=1)

    # T001 wins the tie because its transaction ID comes first.
    assert results["fraud_detected"] == 1
    assert results["precision_at_k"] == pytest.approx(1.0)
