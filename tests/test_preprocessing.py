"""Tests for the FinPulse preprocessing pipeline."""

import numpy as np
import pandas as pd

from finpulse.modeling.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    build_preprocessor,
)


def test_preprocessor_handles_missing_values():
    data = pd.DataFrame(
        {
            **{column: [1.0, 2.0] for column in NUMERICAL_FEATURES},
            **{column: ["A", "B"] for column in CATEGORICAL_FEATURES},
        }
    )

    data.loc[0, "time_since_last_txn_hours"] = np.nan

    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(data)

    assert transformed.shape[0] == 2
    assert np.isfinite(
        transformed.toarray() if hasattr(transformed, "toarray") else transformed
    ).all()


def test_preprocessor_handles_unseen_categories():
    train = pd.DataFrame(
        {
            **{column: [1.0, 2.0] for column in NUMERICAL_FEATURES},
            **{column: ["A", "B"] for column in CATEGORICAL_FEATURES},
        }
    )

    test = pd.DataFrame(
        {
            **{column: [3.0] for column in NUMERICAL_FEATURES},
            **{column: ["NEW"] for column in CATEGORICAL_FEATURES},
        }
    )

    preprocessor = build_preprocessor()

    preprocessor.fit(train)

    transformed = preprocessor.transform(test)

    assert transformed.shape[0] == 1
