"""Fraud investigation outcome labeling for FinPulse."""

import pandas as pd

LABEL_MAPPING = {
    "confirmed_fraud": 1,
    "false_alarm": 0,
}


def build_fraud_labels(
    transactions: pd.DataFrame,
    fraud_reports: pd.DataFrame,
) -> pd.DataFrame:
    """Attach observed fraud outcomes while preserving unknown labels."""

    required_transaction_columns = {"txn_id"}
    required_report_columns = {"txn_id", "resolution"}

    if not required_transaction_columns.issubset(transactions.columns):
        raise ValueError("Transactions must contain txn_id")

    if not required_report_columns.issubset(fraud_reports.columns):
        raise ValueError("Fraud reports must contain txn_id and resolution")

    if transactions["txn_id"].isna().any():
        raise ValueError("Transaction IDs cannot be missing")

    if fraud_reports["txn_id"].isna().any():
        raise ValueError("Fraud report transaction IDs cannot be missing")

    if transactions["txn_id"].duplicated().any():
        raise ValueError("Transaction IDs must be unique")

    if fraud_reports["txn_id"].duplicated().any():
        raise ValueError("Fraud reports must have unique transaction IDs")

    unknown_resolutions = fraud_reports["resolution"].isna() | ~fraud_reports[
        "resolution"
    ].isin(LABEL_MAPPING)

    if unknown_resolutions.any():
        raise ValueError("Fraud reports contain unsupported resolutions")

    unmatched_reports = ~fraud_reports["txn_id"].isin(transactions["txn_id"])

    if unmatched_reports.any():
        raise ValueError("Fraud reports reference unknown transactions")

    labels = fraud_reports[["txn_id", "resolution"]].copy()

    labels["is_fraud"] = labels["resolution"].map(LABEL_MAPPING).astype("Int64")

    result = transactions.merge(
        labels[["txn_id", "is_fraud"]],
        on="txn_id",
        how="left",
        validate="one_to_one",
    )

    result["is_fraud"] = result["is_fraud"].astype("Int64")

    return result
