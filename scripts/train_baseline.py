"""Train and evaluate the initial FinPulse fraud detection baseline."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix

from finpulse.data_processing.labeling import build_fraud_labels
from finpulse.feature_engineering.feature_pipeline import build_feature_dataset
from finpulse.modeling.dataset import build_modeling_dataset
from finpulse.modeling.diagnostics import (
    compare_feature_distributions,
    evaluate_model,
)
from finpulse.modeling.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)
from finpulse.modeling.splitting import chronological_split
from finpulse.modeling.training import build_baseline_model


def main():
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

    features = build_feature_dataset(
        transactions,
        customers,
        merchants,
    )

    labels = build_fraud_labels(
        transactions,
        fraud_reports,
    )

    modeling_data = build_modeling_dataset(features, labels)

    train, validation, test = chronological_split(modeling_data)

    # Select model features
    feature_columns = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    X_train = train[feature_columns]
    y_train = train["is_fraud"].astype(int)

    X_validation = validation[feature_columns]
    y_validation = validation["is_fraud"].astype(int)

    print(f"Training on {len(X_train):,} transactions")

    # Train Logistic Regression
    model = build_baseline_model()
    model.fit(X_train, y_train)

    # Train DummyClassifier
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    # Evaluate both models
    logistic_results = evaluate_model(
        model,
        X_validation,
        y_validation,
    )

    dummy_results = evaluate_model(
        dummy,
        X_validation,
        y_validation,
    )

    comparison = pd.DataFrame(
        {
            "Logistic Regression": logistic_results,
            "DummyClassifier": dummy_results,
        }
    )

    print("\nModel comparison:")
    print(comparison)

    # Keep detailed classification diagnostics
    predictions = model.predict(X_validation)

    print("\nValidation classification report:")
    print(classification_report(y_validation, predictions))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_validation, predictions))

    # Investigate feature distributions
    diagnostic_features = [
        "amount",
        "risk_score",
        "amount_to_monthly_spend_ratio",
        "txn_count_last_24h",
        "txn_count_last_7d",
    ]

    distribution = compare_feature_distributions(
        train,
        diagnostic_features,
    )

    print("\nFeature distributions by fraud outcome:")
    print(distribution)

    print(f"\nTest dataset reserved: {len(test):,} transactions")


if __name__ == "__main__":
    main()
