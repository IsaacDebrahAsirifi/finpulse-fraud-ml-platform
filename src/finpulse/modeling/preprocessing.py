"""Preprocessing pipeline for FinPulse fraud detection."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = [
    "amount",
    "is_international",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "account_age_months",
    "avg_monthly_spend",
    "credit_limit",
    "risk_score",
    "amount_to_monthly_spend_ratio",
    "amount_to_credit_limit_ratio",
    "txn_count_last_24h",
    "txn_count_last_7d",
    "time_since_last_txn_hours",
]

CATEGORICAL_FEATURES = [
    "currency",
    "country",
    "channel",
    "merchant_category",
]


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing for numerical and categorical features."""

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
