"""Run the FinPulse data validation pipeline."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from finpulse.data_processing.pipeline import run_pipeline


def main():
    data_dir = Path("data/raw")

    # Generate a unique identifier for this pipeline execution
    run_timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    run_id = uuid4().hex[:8]

    report_path = Path(f"reports/data_quality/quality_{run_timestamp}_{run_id}.json")

    labeled_transactions = run_pipeline(
        data_dir,
        report_path=report_path,
        run_id=run_id,
    )

    print("Pipeline completed successfully.")
    print(f"Total transactions: {len(labeled_transactions):,}")

    print("\nFraud label distribution:")
    print(labeled_transactions["is_fraud"].value_counts(dropna=False))

    print(f"\nData quality report saved to: {report_path}")


if __name__ == "__main__":
    main()
