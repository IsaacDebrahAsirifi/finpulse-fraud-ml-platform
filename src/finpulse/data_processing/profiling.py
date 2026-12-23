"""Profile compressed FinPulse datasets and print a JSON summary."""

import argparse
import gzip
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from finpulse.logging_config import configure_logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProfileConfig:
    """Fields to check in addition to the standard column and row statistics."""

    identifier: str
    timestamp: str | None = None
    categories: tuple[str, ...] = ()


DATASETS = {
    "transactions.csv.gz": ProfileConfig("txn_id", "timestamp", ("currency",)),
    "customer-profiles.json.gz": ProfileConfig("customer_id"),
    "merchant-directory.csv.gz": ProfileConfig("merchant_id"),
    "fraud-reports.json.gz": ProfileConfig("report_id", "timestamp", ("resolution",)),
    "device-fingerprints.csv.gz": ProfileConfig("session_id"),
}


def _read_dataset(path: Path, identifier: str) -> pd.DataFrame:
    if path.name.endswith(".csv.gz"):
        # Preserve leading zeros in identifiers and literal codes such as NA.
        return pd.read_csv(
            path, dtype={identifier: "string"}, keep_default_na=False, na_values=[""]
        )
    if path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            records = json.load(stream)
        if not isinstance(records, list) or not all(
            isinstance(row, dict) for row in records
        ):
            raise ValueError(f"{path}: expected a JSON array of objects")
        return pd.DataFrame.from_records(records)
    raise ValueError(f"{path}: expected .csv.gz or .json.gz")


def _comparison_value(value: object) -> object:
    # Pandas needs hashable cells. Keep nested values distinct from literal strings.
    if isinstance(value, (list, dict)):
        return (json.dumps(value, sort_keys=True),)
    return value


def _timestamp_summary(values: pd.Series) -> dict:
    """Treat naive timestamps as UTC and exclude invalid entries from bounds."""
    parsed = pd.to_datetime(values, format="mixed", errors="coerce", utc=True)
    earliest, latest = parsed.min(), parsed.max()
    return {
        "earliest": earliest.isoformat() if pd.notna(earliest) else None,
        "latest": latest.isoformat() if pd.notna(latest) else None,
        "invalid_count": int((values.notna() & parsed.isna()).sum()),
    }


def profile_dataset(path: Path, config: ProfileConfig) -> dict:
    """Count repeats after the first row or non-null ID and summarize each column."""
    frame = _read_dataset(path, config.identifier)
    required = {config.identifier, *config.categories}
    if config.timestamp:
        required.add(config.timestamp)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing configured columns {sorted(missing)}")

    comparison = frame
    if path.name.endswith(".json.gz"):
        comparison = frame.map(_comparison_value)

    return {
        "record_count": len(frame),
        "columns": frame.columns.tolist(),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing_counts": frame.isna().sum().to_dict(),
        "missing_percentages": (
            (frame.isna().sum() / len(frame) * 100).to_dict()
            if len(frame) > 0
            else {column: 0.0 for column in frame.columns}
        ),
        "duplicate_rows": int(comparison.duplicated().sum()),
        "identifier": config.identifier,
        "duplicate_ids": int(frame[config.identifier].dropna().duplicated().sum()),
        "timestamps": {config.timestamp: _timestamp_summary(frame[config.timestamp])}
        if config.timestamp
        else {},
        "distributions": {
            field: frame[field].value_counts().to_dict() for field in config.categories
        },
    }


configure_logging()


def main() -> None:
    """Profile the five configured files, one at a time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    reports = {}

    try:
        for name, config in DATASETS.items():
            logger.info("Starting profiling: %s", name)

            report = profile_dataset(
                args.data_dir / name,
                config,
            )

            reports[name] = report

            logger.info(
                "Completed profiling: %s (%d records)",
                name,
                report["record_count"],
            )

    except (OSError, ValueError) as error:
        logger.error("Profiling failed: %s", error)
        parser.error(str(error))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
