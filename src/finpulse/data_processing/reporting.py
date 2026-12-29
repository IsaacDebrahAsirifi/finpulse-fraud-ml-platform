"""Data quality reporting utilities for FinPulse."""

import json
from datetime import UTC, datetime
from pathlib import Path


def save_quality_report(report: dict, output_path: Path) -> None:
    """Save a data quality report as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_with_metadata = {
        "generated_at": datetime.now(UTC).isoformat(),
        **report,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report_with_metadata,
            file,
            indent=2,
        )
