import pandas as pd

from finpulse.data_processing.labeling import build_fraud_labels


def test_build_fraud_labels_preserves_unknown():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003", "T004"],
            "amount": [100, 200, 300, 400],
        }
    )

    fraud_reports = pd.DataFrame(
        {
            "txn_id": ["T001", "T002"],
            "resolution": ["confirmed_fraud", "false_alarm"],
        }
    )

    result = build_fraud_labels(transactions, fraud_reports)

    assert result["is_fraud"].tolist()[:2] == [1, 0]

    assert pd.isna(result.loc[2, "is_fraud"])
    assert pd.isna(result.loc[3, "is_fraud"])

    assert len(result) == 4


import pytest


def test_build_fraud_labels_rejects_invalid_resolution():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002"],
        }
    )

    fraud_reports = pd.DataFrame(
        {
            "txn_id": ["T001"],
            "resolution": ["pending"],
        }
    )

    with pytest.raises(
        ValueError,
        match="unsupported resolutions",
    ):
        build_fraud_labels(transactions, fraud_reports)


def test_build_fraud_labels_rejects_duplicate_transactions():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T001"],
        }
    )

    fraud_reports = pd.DataFrame(
        {
            "txn_id": ["T001"],
            "resolution": ["confirmed_fraud"],
        }
    )

    with pytest.raises(
        ValueError,
        match="Transaction IDs must be unique",
    ):
        build_fraud_labels(transactions, fraud_reports)


def test_build_fraud_labels_rejects_unmatched_reports():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002"],
        }
    )

    fraud_reports = pd.DataFrame(
        {
            "txn_id": ["T999"],
            "resolution": ["confirmed_fraud"],
        }
    )

    with pytest.raises(
        ValueError,
        match="Fraud reports reference unknown transactions",
    ):
        build_fraud_labels(transactions, fraud_reports)


def test_build_fraud_labels_rejects_duplicate_reports():
    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002"],
        }
    )

    fraud_reports = pd.DataFrame(
        {
            "txn_id": ["T001", "T001"],
            "resolution": ["confirmed_fraud", "false_alarm"],
        }
    )

    with pytest.raises(
        ValueError,
        match="Fraud reports must have unique transaction IDs",
    ):
        build_fraud_labels(transactions, fraud_reports)
