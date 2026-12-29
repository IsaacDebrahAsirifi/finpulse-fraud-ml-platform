import gzip
import json

import pandas as pd
import pytest

from finpulse.data_processing.pipeline import run_pipeline


@pytest.fixture
def sample_data_dir(tmp_path):
    """Create small FinPulse datasets for pipeline testing."""

    transactions = pd.DataFrame(
        {
            "txn_id": ["T001", "T002", "T003"],
            "timestamp": [
                "2025-01-01 10:00:00",
                "2025-01-02 11:00:00",
                "2025-01-03 12:00:00",
            ],
            "card_id": ["C001", "C002", "C003"],
            "merchant_id": ["M001", "M002", "M001"],
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002"],
            "name": ["Store A", "Store B"],
        }
    )

    customers = [
        {"customer_id": "U001", "card_id": "C001"},
        {"customer_id": "U002", "card_id": "C002"},
        {"customer_id": "U003", "card_id": "C003"},
    ]

    fraud_reports = [
        {
            "report_id": "F001",
            "txn_id": "T001",
            "resolution": "confirmed_fraud",
        },
        {
            "report_id": "F002",
            "txn_id": "T002",
            "resolution": "false_alarm",
        },
    ]

    devices = pd.DataFrame(
        {
            "session_id": ["S001", "S002"],
            "txn_id": ["T001", "T003"],
        }
    )

    transactions.to_csv(
        tmp_path / "transactions.csv.gz",
        index=False,
        compression="gzip",
    )

    merchants.to_csv(
        tmp_path / "merchant-directory.csv.gz",
        index=False,
        compression="gzip",
    )

    devices.to_csv(
        tmp_path / "device-fingerprints.csv.gz",
        index=False,
        compression="gzip",
    )

    with gzip.open(
        tmp_path / "customer-profiles.json.gz",
        "wt",
        encoding="utf-8",
    ) as file:
        json.dump(customers, file)

    with gzip.open(
        tmp_path / "fraud-reports.json.gz",
        "wt",
        encoding="utf-8",
    ) as file:
        json.dump(fraud_reports, file)

    return tmp_path


def test_pipeline_success(sample_data_dir):
    result = run_pipeline(sample_data_dir)

    assert len(result) == 3
    assert result["is_fraud"].tolist()[:2] == [1, 0]
    assert pd.isna(result.loc[2, "is_fraud"])


def test_pipeline_rejects_unknown_merchant(sample_data_dir):
    transactions_path = sample_data_dir / "transactions.csv.gz"

    transactions = pd.read_csv(transactions_path)

    # Introduce a merchant that does not exist.
    transactions.loc[0, "merchant_id"] = "M999"

    transactions.to_csv(
        transactions_path,
        index=False,
        compression="gzip",
    )

    with pytest.raises(
        ValueError,
        match="unmatched references",
    ):
        run_pipeline(sample_data_dir)


def test_pipeline_saves_failure_report(sample_data_dir):
    transactions_path = sample_data_dir / "transactions.csv.gz"

    transactions = pd.read_csv(transactions_path)
    transactions.loc[0, "merchant_id"] = "M999"

    transactions.to_csv(
        transactions_path,
        index=False,
        compression="gzip",
    )

    report_path = sample_data_dir / "reports" / "failure.json"

    with pytest.raises(ValueError, match="unmatched references"):
        run_pipeline(sample_data_dir, report_path=report_path)

    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["status"] == "failed"
    assert report["failed_stage"] == "validating_references"
    assert report["error_type"] == "ValueError"
    assert "unmatched references" in report["error"]
