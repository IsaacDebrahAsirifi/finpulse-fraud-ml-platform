"""Train the baseline FinPulse fraud detection model."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from finpulse.modeling.preprocessing import build_preprocessor


def build_baseline_model() -> Pipeline:
    """Combine preprocessing and Logistic Regression."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
