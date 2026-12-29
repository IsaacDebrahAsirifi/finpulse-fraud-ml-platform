"""Cross-dataset integrity checks for FinPulse."""

import pandas as pd


def count_unmatched_references(
    source: pd.DataFrame,
    reference: pd.DataFrame,
    key: str,
) -> int:
    """Count source rows whose non-null keys have no reference match."""

    reference_keys = reference[key].dropna()

    unmatched = source[key].notna() & ~source[key].isin(reference_keys)

    return int(unmatched.sum())


def reference_coverage(
    source: pd.DataFrame,
    reference: pd.DataFrame,
    key: str,
) -> dict:
    """Calculate the coverage of reference keys in the source dataset."""

    reference_keys = reference[key].dropna()
    source_keys = source[key]
    valid_keys = source_keys.dropna()

    matched = valid_keys.isin(reference_keys).sum()
    unmatched = len(valid_keys) - matched
    missing = source_keys.isna().sum()
    coverage = int(matched) / len(source_keys) * 100 if len(source_keys) > 0 else 0

    return {
        "total": len(source_keys),
        "matched": int(matched),
        "unmatched": int(unmatched),
        "missing": int(missing),
        "match_percentage": coverage,
    }
