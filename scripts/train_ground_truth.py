"""Train FinPulse baseline using synthetic ground-truth labels."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_score, recall_score

from finpulse.feature_engineering.feature_pipeline import build_feature_dataset
from finpulse.modeling.dataset import build_modeling_dataset
from finpulse.modeling.diagnostics import evaluate_model
from finpulse.modeling.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)
from finpulse.modeling.ranking import evaluate_daily_top_k
from finpulse.modeling.splitting import chronological_split
from finpulse.modeling.training import build_baseline_model


def main():
    data_dir = "data/v2"

    # Load synthetic datasets
    transactions = pd.read_csv(f"{data_dir}/transactions.csv.gz")

    customers = pd.read_json(
        f"{data_dir}/customer-profiles.json.gz",
        compression="gzip",
    )

    merchants = pd.read_csv(f"{data_dir}/merchant-directory.csv.gz")

    ground_truth = pd.read_csv(f"{data_dir}/transaction-ground-truth.csv.gz")

    # Build transaction features
    features = build_feature_dataset(
        transactions,
        customers,
        merchants,
    )

    # Attach synthetic ground-truth labels
    modeling_data = build_modeling_dataset(
        features,
        ground_truth,
    )

    # Chronological splitting
    train, validation, test = chronological_split(modeling_data)

    feature_columns = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    X_train = train[feature_columns]
    y_train = train["is_fraud"].astype(int)

    X_validation = validation[feature_columns]
    y_validation = validation["is_fraud"].astype(int)

    print("\nTraining label distribution:")
    print(y_train.value_counts())

    print("\nValidation label distribution:")
    print(y_validation.value_counts())

    # Train Logistic Regression
    model = build_baseline_model()
    model.fit(X_train, y_train)

    # Train DummyClassifier
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    # Evaluate models
    results = pd.DataFrame(
        {
            "Logistic Regression": evaluate_model(
                model,
                X_validation,
                y_validation,
            ),
            "DummyClassifier": evaluate_model(
                dummy,
                X_validation,
                y_validation,
            ),
        }
    )

    print("\nDataset V2 model comparison:")
    print(results)

    # Examine different fraud classification thresholds
    probabilities = model.predict_proba(X_validation)[:, 1]

    print("\nThreshold comparison:")

    for threshold in [0.3, 0.5, 0.7, 0.9]:
        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0,
        )

        alerts = predictions.sum()

        print(
            f"Threshold: {threshold:.1f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"Fraud alerts: {alerts:,}"
        )

    # Evaluate daily investigation capacity
    ranking_data = validation[["txn_id", "timestamp", "amount", "is_fraud"]].copy()

    ranking_data["fraud_score"] = probabilities

    ranking_results = evaluate_daily_top_k(
        ranking_data,
        k=100,
    )

    print("\nDaily Top-100 Investigation Results:")

    for metric, value in ranking_results.items():
        print(f"{metric}: {value}")

    print(f"\nTest dataset reserved: {len(test):,} transactions")


if __name__ == "__main__":
    main()
