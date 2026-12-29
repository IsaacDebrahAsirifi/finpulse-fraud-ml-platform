"""Tests for cross-dataset integrity checks."""

import pandas as pd

from finpulse.data_processing.integrity import (
    count_unmatched_references,
    reference_coverage,
)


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


def test_reference_coverage():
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

    result = reference_coverage(
        transactions,
        customers,
        "card_id",
    )

    assert result["total"] == 4
    assert result["matched"] == 2
    assert result["unmatched"] == 1
    assert result["missing"] == 1
    assert result["match_percentage"] == 50.0


def test_reference_coverage_empty_source():
    transactions = pd.DataFrame({"card_id": []})
    customers = pd.DataFrame({"card_id": ["C100", "C200"]})

    result = reference_coverage(
        transactions,
        customers,
        "card_id",
    )

    assert result == {
        "total": 0,
        "matched": 0,
        "unmatched": 0,
        "missing": 0,
        "match_percentage": 0.0,
    }
