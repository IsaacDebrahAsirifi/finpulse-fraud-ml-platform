"""Build modeling datasets from features and observed fraud outcomes."""

import pandas as pd


def build_modeling_dataset(
    features: pd.DataFrame,
    labeled_transactions: pd.DataFrame,
) -> pd.DataFrame:
    """Attach observed fraud labels to engineered transaction features."""

    labels = labeled_transactions[["txn_id", "is_fraud"]].copy()

    if features["txn_id"].isna().any():
        raise ValueError("Feature transaction IDs cannot be missing")

    if not features["txn_id"].is_unique:
        raise ValueError("Feature transaction IDs must be unique")

    if labels["txn_id"].isna().any():
        raise ValueError("Label transaction IDs cannot be missing")

    if not labels["txn_id"].is_unique:
        raise ValueError("Label transaction IDs must be unique")

    modeling_data = features.merge(
        labels,
        on="txn_id",
        how="left",
        validate="one_to_one",
    )

    if len(modeling_data) != len(features):
        raise ValueError("Modeling dataset changed the transaction count")

    return modeling_data
