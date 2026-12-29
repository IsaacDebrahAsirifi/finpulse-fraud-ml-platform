"""Data validation and labeling pipeline for FinPulse."""

import logging
from pathlib import Path

import pandas as pd

from finpulse.data_processing.labeling import build_fraud_labels
from finpulse.data_processing.reporting import save_quality_report
from finpulse.data_processing.validation import (
    validate_reference,
    validate_unique_keys,
)

logger = logging.getLogger(__name__)


def run_pipeline(
    data_dir: Path,
    report_path: Path | None = None,
    run_id: str | None = None,
) -> pd.DataFrame:
    """Load datasets, validate relationships, and attach fraud labels."""
    stage = "loading_data"

    try:
        # Load datasets
        transactions = pd.read_csv(data_dir / "transactions.csv.gz")

        customers = pd.read_json(
            data_dir / "customer-profiles.json.gz",
            compression="gzip",
        )

        merchants = pd.read_csv(data_dir / "merchant-directory.csv.gz")

        fraud_reports = pd.read_json(
            data_dir / "fraud-reports.json.gz",
            compression="gzip",
        )

        devices = pd.read_csv(data_dir / "device-fingerprints.csv.gz")

        validations = {}

        stage = "validating_unique_keys"

        # Validate unique identifiers
        validations["transaction_ids"] = validate_unique_keys(transactions, "txn_id")

        validations["customer_cards"] = validate_unique_keys(customers, "card_id")

        validations["merchant_ids"] = validate_unique_keys(merchants, "merchant_id")

        validations["fraud_report_ids"] = validate_unique_keys(
            fraud_reports, "report_id"
        )

        validations["device_session_ids"] = validate_unique_keys(devices, "session_id")

        stage = "validating_references"

        # Validate dataset relationships
        validations["customer_references"] = validate_reference(
            transactions, customers, "card_id"
        )

        validations["merchant_references"] = validate_reference(
            transactions, merchants, "merchant_id"
        )

        validations["device_references"] = validate_reference(
            devices, transactions, "txn_id"
        )

        validations["fraud_references"] = validate_reference(
            fraud_reports, transactions, "txn_id"
        )

        stage = "building_labels"
        # Attach fraud investigation outcomes
        labeled_transactions = build_fraud_labels(
            transactions,
            fraud_reports,
        )

        if report_path is not None:
            report = {
                "pipeline": "finpulse_data_validation",
                "run_id": run_id,
                "status": "success",
                "datasets": {
                    "transactions": len(transactions),
                    "customers": len(customers),
                    "merchants": len(merchants),
                    "devices": len(devices),
                    "fraud_reports": len(fraud_reports),
                },
                "validations": validations,
                "labels": {
                    "confirmed_fraud": int(
                        (labeled_transactions["is_fraud"] == 1).sum()
                    ),
                    "false_alarm": int((labeled_transactions["is_fraud"] == 0).sum()),
                    "unknown": int(labeled_transactions["is_fraud"].isna().sum()),
                },
                "known_limitations": [
                    (
                        "Fraud-report timestamps are not reliable "
                        "label-availability timestamps."
                    )
                ],
            }

            stage = "saving_success_report"

            save_quality_report(report, report_path)

        return labeled_transactions

    except Exception as error:
        logger.exception("FinPulse pipeline failed at stage: %s", stage)

        if report_path is not None:
            failure_report = {
                "pipeline": "finpulse_data_validation",
                "run_id": run_id,
                "status": "failed",
                "failed_stage": stage,
                "error_type": type(error).__name__,
                "error": str(error),
            }

            try:
                save_quality_report(failure_report, report_path)
            except OSError:
                logger.exception("Could not save failure report")

        raise
