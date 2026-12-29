"""Validate fraud labels against the FinPulse datasets."""

import pandas as pd

from finpulse.data_processing.labeling import build_fraud_labels


def main():
    transactions = pd.read_csv("data/raw/transactions.csv.gz")

    fraud_reports = pd.read_json(
        "data/raw/fraud-reports.json.gz",
        compression="gzip",
    )

    labeled = build_fraud_labels(
        transactions,
        fraud_reports,
    )

    counts = labeled["is_fraud"].value_counts(dropna=False)

    print("Fraud label distribution:")
    print(counts)

    assert len(labeled) == len(transactions)
    assert labeled["is_fraud"].dtype == pd.Int64Dtype()
    assert counts.get(1, 0) == 12671
    assert counts.get(0, 0) == 2329
    assert labeled["is_fraud"].isna().sum() == 985000

    print("\nAll labeling integration checks passed.")


if __name__ == "__main__":
    main()
