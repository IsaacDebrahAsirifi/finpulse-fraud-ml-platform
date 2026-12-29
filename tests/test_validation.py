import pandas as pd
import pytest

from finpulse.data_processing.validation import validate_reference, validate_unique_keys


def test_validate_reference_rejects_unmatched_keys():
    transactions = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002", "M999"],
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002"],
        }
    )

    with pytest.raises(
        ValueError,
        match="1 unmatched references",
    ):
        validate_reference(
            transactions,
            merchants,
            "merchant_id",
        )


def test_validate_reference_rejects_missing_keys():
    transactions = pd.DataFrame(
        {
            "merchant_id": ["M001", None],
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002"],
        }
    )

    with pytest.raises(
        ValueError,
        match="1 missing references",
    ):
        validate_reference(
            transactions,
            merchants,
            "merchant_id",
        )


def test_validate_reference_success():
    transactions = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002", "M001"],
        }
    )

    merchants = pd.DataFrame(
        {
            "merchant_id": ["M001", "M002", "M003"],
        }
    )

    result = validate_reference(
        transactions,
        merchants,
        "merchant_id",
    )

    assert result["total"] == 3
    assert result["matched"] == 3
    assert result["unmatched"] == 0
    assert result["missing"] == 0
    assert result["match_percentage"] == 100.0


def test_validate_unique_keys_success():
    merchants = pd.DataFrame({"merchant_id": ["M001", "M002", "M003"]})

    result = validate_unique_keys(merchants, "merchant_id")

    assert result["unique"] is True
    assert result["duplicates"] == 0
    assert result["missing"] == 0


def test_validate_unique_keys_rejects_duplicates():
    merchants = pd.DataFrame({"merchant_id": ["M001", "M002", "M001"]})

    with pytest.raises(
        ValueError,
        match="1 duplicate values",
    ):
        validate_unique_keys(merchants, "merchant_id")


def test_validate_unique_keys_rejects_missing_values():
    merchants = pd.DataFrame({"merchant_id": ["M001", None, "M003"]})

    with pytest.raises(
        ValueError,
        match="1 missing values",
    ):
        validate_unique_keys(merchants, "merchant_id")
