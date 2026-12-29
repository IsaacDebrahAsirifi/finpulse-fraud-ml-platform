"""Critical data integrity validation for FinPulse."""

import pandas as pd

from finpulse.data_processing.integrity import reference_coverage


def validate_reference(
    source: pd.DataFrame,
    reference: pd.DataFrame,
    key: str,
) -> dict:
    """Validate that every source key exists in the reference dataset."""

    result = reference_coverage(
        source,
        reference,
        key,
    )

    if result["unmatched"] > 0:
        raise ValueError(
            f"Integrity validation failed for {key}: "
            f"{result['unmatched']} unmatched references"
        )

    if result["missing"] > 0:
        raise ValueError(
            f"Integrity validation failed for {key}: "
            f"{result['missing']} missing references"
        )

    return result


def validate_unique_keys(
    frame: pd.DataFrame,
    key: str,
) -> dict:
    """Validate that the specified column contains unique, non-null keys."""

    if key not in frame.columns:
        raise ValueError(f"Missing required column: {key}")

    duplicate_count = int(frame[key].duplicated().sum())
    missing_count = int(frame[key].isna().sum())

    if duplicate_count > 0:
        raise ValueError(
            f"Uniqueness validation failed for {key}: "
            f"{duplicate_count} duplicate values"
        )

    if missing_count > 0:
        raise ValueError(
            f"Uniqueness validation failed for {key}: {missing_count} missing values"
        )

    return {
        "key": key,
        "total": len(frame),
        "duplicates": duplicate_count,
        "missing": missing_count,
        "unique": True,
    }
