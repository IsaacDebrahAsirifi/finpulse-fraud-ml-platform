"""Diagnostic utilities for FinPulse fraud detection."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, X, y) -> dict:
    """Calculate classification and ranking metrics."""

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "average_precision": average_precision_score(y, probabilities),
    }


def compare_feature_distributions(
    data: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Compare numerical feature averages by observed fraud outcome."""

    return data.groupby("is_fraud")[feature_columns].mean().T
