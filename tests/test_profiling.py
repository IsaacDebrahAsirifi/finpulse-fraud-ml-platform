import gzip
import json
import sys

import pytest

from finpulse.data_processing.profiling import (
    DATASETS,
    ProfileConfig,
    main,
    profile_dataset,
)


@pytest.fixture
def compressed(tmp_path):
    def write(name, content):
        path = tmp_path / name
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(content)
        return path

    return write


def test_csv_profile(compressed):
    path = compressed(
        "sample.csv.gz",
        """key,time,currency,amount
01,2025-03-02,USD,3
01,2025-03-02,USD,3
01,2025-03-01T02:00:00+02:00,CAD,5
1,bad,,1
,,NA,2
,,USD,4
""",
    )
    report = profile_dataset(path, ProfileConfig("key", "time", ("currency",)))
    assert report["record_count"] == 6
    assert report["columns"] == ["key", "time", "currency", "amount"]
    assert report["dtypes"]["amount"] == "int64"
    assert report["missing_counts"] == {"key": 2, "time": 2, "currency": 1, "amount": 0}
    assert report["duplicate_rows"] == 1
    assert report["duplicate_ids"] == 2
    assert report["timestamps"]["time"] == {
        "earliest": "2025-03-01T00:00:00+00:00",
        "latest": "2025-03-02T00:00:00+00:00",
        "invalid_count": 1,
    }
    assert report["distributions"]["currency"] == {"USD": 3, "CAD": 1, "NA": 1}
    assert report["missing_percentages"]["key"] == pytest.approx(33.333333)
    assert report["missing_percentages"]["currency"] == pytest.approx(16.666667)
    assert report["missing_percentages"]["amount"] == 0.0


def test_nested_json(compressed):
    row = {"customer_id": "A", "typical_categories": ["food", "travel"]}
    path = compressed(
        "customer-profiles.json.gz", json.dumps([row, row, {"customer_id": "B"}])
    )
    report = profile_dataset(path, DATASETS[path.name])
    assert report["missing_counts"]["typical_categories"] == 1
    assert report["duplicate_rows"] == report["duplicate_ids"] == 1
    assert report["timestamps"] == {}


@pytest.mark.parametrize("content", ['{"id": 1}', "[1, 2]"])
def test_invalid_json_shape(compressed, content):
    with pytest.raises(ValueError, match="array of objects"):
        profile_dataset(compressed("data.json.gz", content), ProfileConfig("id"))


def test_missing_identifier(compressed):
    with pytest.raises(ValueError, match="missing configured columns.*key"):
        profile_dataset(compressed("data.csv.gz", "id\n1\n"), ProfileConfig("key"))


def test_cli(tmp_path, compressed, monkeypatch, capsys):
    compressed("transactions.csv.gz", "txn_id,timestamp,currency\n1,,EUR\n")
    compressed("merchant-directory.csv.gz", "merchant_id\n1\n")
    compressed("device-fingerprints.csv.gz", "session_id\n1\n")
    compressed("customer-profiles.json.gz", '[{"customer_id":"A"}]')
    compressed(
        "fraud-reports.json.gz",
        '[{"report_id":"R","timestamp":null,"resolution":"false_alarm"}]',
    )
    monkeypatch.setattr(sys, "argv", ["profiling", "--data-dir", str(tmp_path)])
    main()
    reports = json.loads(capsys.readouterr().out)
    assert reports.keys() == DATASETS.keys()
    fraud = reports["fraud-reports.json.gz"]
    assert fraud["distributions"]["resolution"] == {"false_alarm": 1}
    assert fraud["timestamps"]["timestamp"] == {
        "earliest": None,
        "latest": None,
        "invalid_count": 0,
    }


def test_missing_dataset(tmp_path):
    missing_file = tmp_path / "missing.csv.gz"

    with pytest.raises(FileNotFoundError):
        profile_dataset(
            missing_file,
            ProfileConfig("txn_id"),
        )
