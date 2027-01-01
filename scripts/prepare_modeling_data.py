"""Prepare FinPulse datasets for baseline model training."""

import pandas as pd

from finpulse.data_processing.labeling import build_fraud_labels
from finpulse.feature_engineering.feature_pipeline import build_feature_dataset
from finpulse.modeling.dataset import build_modeling_dataset
from finpulse.modeling.splitting import chronological_split


def main():
    # Load data
    transactions = pd.read_csv("data/raw/transactions.csv.gz")

    customers = pd.read_json(
        "data/raw/customer-profiles.json.gz",
        compression="gzip",
    )

    merchants = pd.read_csv("data/raw/merchant-directory.csv.gz")

    fraud_reports = pd.read_json(
        "data/raw/fraud-reports.json.gz",
        compression="gzip",
    )

    # Build features
    features = build_feature_dataset(
        transactions,
        customers,
        merchants,
    )

    # Build observed fraud labels
    labeled_transactions = build_fraud_labels(
        transactions,
        fraud_reports,
    )

    # Combine features with labels
    modeling_data = build_modeling_dataset(
        features,
        labeled_transactions,
    )

    print(
        "Total transactions:",
        len(modeling_data),
    )

    print(
        "Transactions with observed labels:",
        modeling_data["is_fraud"].notna().sum(),
    )

    print(
        "Transactions without observed labels:",
        modeling_data["is_fraud"].isna().sum(),
    )

    # Split chronologically
    train, validation, test = chronological_split(modeling_data)

    print(
        "Total transactions across all splits:",
        len(train) + len(validation) + len(test),
    )

    # Display results
    for name, dataset in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test),
    ]:
        print(f"\n{name} dataset")
        print(f"Total transactions: {len(dataset):,}")

        print("Label distribution:")
        print(dataset["is_fraud"].value_counts(dropna=False))

        if not dataset.empty:
            print(
                "Date range:",
                dataset["timestamp"].min(),
                "to",
                dataset["timestamp"].max(),
            )


if __name__ == "__main__":
    main()
