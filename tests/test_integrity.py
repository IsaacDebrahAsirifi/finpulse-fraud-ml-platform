"""Tests for cross-dataset integrity checks."""

import pandas as pd

from finpulse.data_processing.integrity import count_unmatched_references


def test_count_unmatched_references():
    transactions = pd.DataFrame(
        {
            "card_id": ["C100", "C200", "C300", None],
        }
    )

    customers = pd.DataFrame(
        {
            "card_id": ["C100", "C200"],
        }
    )

    result = count_unmatched_references(
        transactions,
        customers,
        "card_id",
    )

    assert result == 1
