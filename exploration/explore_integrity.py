"""Explore relationships between FinPulse datasets."""

import pandas as pd

from finpulse.data_processing.integrity import reference_coverage

# Load the datasets
transactions = pd.read_csv("data/raw/transactions.csv.gz")
customers = pd.read_json("data/raw/customer-profiles.json.gz", compression="gzip")
merchants = pd.read_csv("data/raw/merchant-directory.csv.gz")

# Check customer coverage
customer_coverage = reference_coverage(
    transactions,
    customers,
    "card_id",
)

# Check merchant coverage
merchant_coverage = reference_coverage(
    transactions,
    merchants,
    "merchant_id",
)

print("Customer coverage:")
print(customer_coverage)

print("\nMerchant coverage:")
print(merchant_coverage)

# Check whether customer card identifiers are unique
duplicate_customer_cards = customers["card_id"].duplicated().sum()

# Check whether merchant identifiers are unique
duplicate_merchant_ids = merchants["merchant_id"].duplicated().sum()

print("\nReference-key uniqueness:")
print(f"Duplicate customer card IDs: {duplicate_customer_cards}")
print(f"Duplicate merchant IDs: {duplicate_merchant_ids}")


# Load device and fraud-report datasets
devices = pd.read_csv("data/raw/device-fingerprints.csv.gz")

fraud_reports = pd.read_json(
    "data/raw/fraud-reports.json.gz",
    compression="gzip",
)

# Check device references against transactions
device_coverage = reference_coverage(
    devices,
    transactions,
    "txn_id",
)

# Check fraud-report references against transactions
fraud_coverage = reference_coverage(
    fraud_reports,
    transactions,
    "txn_id",
)

print("\nDevice reference integrity:")
print(device_coverage)

print("\nFraud report reference integrity:")
print(fraud_coverage)


# Check multiple device records per transaction
duplicate_device_txns = devices["txn_id"].dropna().duplicated().sum()

# Check multiple fraud reports per transaction
duplicate_fraud_txns = fraud_reports["txn_id"].dropna().duplicated().sum()

print("\nRelationship cardinality:")
print(f"Repeated transaction IDs in devices: {duplicate_device_txns}")
print(f"Repeated transaction IDs in fraud reports: {duplicate_fraud_txns}")


# Count device records per transaction
device_counts = devices.groupby("txn_id").size()

# Count transactions having more than one device record
transactions_with_multiple_devices = (device_counts > 1).sum()

# Find the maximum number of device records for one transaction
max_device_records = device_counts.max()

# Examine the distribution
device_record_distribution = device_counts.value_counts().sort_index()

print("\nDevice multiplicity analysis:")
print(
    "Transactions with multiple device records:",
    transactions_with_multiple_devices,
)
print("Maximum device records per transaction:", max_device_records)

print("\nDevice records per transaction:")
print(device_record_distribution)



# Join fraud reports with their corresponding transactions
fraud_timeline = fraud_reports.merge(
    transactions[["txn_id", "timestamp"]],
    on="txn_id",
    how="left",
    validate="many_to_one",
    suffixes=("_report", "_transaction"),
)

# Convert timestamps to datetime
fraud_timeline["timestamp_report"] = pd.to_datetime(
    fraud_timeline["timestamp_report"],
    utc=True,
)

fraud_timeline["timestamp_transaction"] = pd.to_datetime(
    fraud_timeline["timestamp_transaction"],
    utc=True,
)

# Calculate reporting delay
fraud_timeline["reporting_delay"] = (
    fraud_timeline["timestamp_report"]
    - fraud_timeline["timestamp_transaction"]
)

print("\nFraud reporting timeline:")
print(
    "Reports before transactions:",
    (fraud_timeline["reporting_delay"] < pd.Timedelta(0)).sum(),
)

print(
    "Reports at transaction time:",
    (fraud_timeline["reporting_delay"] == pd.Timedelta(0)).sum(),
)

print(
    "Reports after transactions:",
    (fraud_timeline["reporting_delay"] > pd.Timedelta(0)).sum(),
)


# Identify fraud reports occurring before their transactions
negative_delays = fraud_timeline[
    fraud_timeline["reporting_delay"] < pd.Timedelta(0)
]

print("\nExamples of negative reporting delays:")

print(
    negative_delays[
        [
            "txn_id",
            "timestamp_transaction",
            "timestamp_report",
            "reporting_delay",
            "resolution",
        ]
    ].head(10).to_string(index=False)
)


# Map fraud-report resolutions to labels
label_mapping = {
    "confirmed_fraud": 1,
    "false_alarm": 0,
}

fraud_labels = fraud_reports[
    ["txn_id", "resolution"]
].copy()

fraud_labels["is_fraud"] = (
    fraud_labels["resolution"].map(label_mapping)
)

# Join labels to transactions
labeled_transactions = transactions.merge(
    fraud_labels[["txn_id", "is_fraud"]],
    on="txn_id",
    how="left",
    validate="one_to_one",
)

print("\nFraud label distribution:")
print(labeled_transactions["is_fraud"].value_counts(dropna=False))