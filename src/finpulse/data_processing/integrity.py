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
