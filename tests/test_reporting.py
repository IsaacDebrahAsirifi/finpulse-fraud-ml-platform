import json

from finpulse.data_processing.reporting import save_quality_report


def test_save_quality_report(tmp_path):
    report = {
        "pipeline": "finpulse_data_validation",
        "status": "success",
        "transactions": 100,
    }

    output_path = tmp_path / "reports" / "quality.json"

    save_quality_report(report, output_path)

    assert output_path.exists()

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved_report["pipeline"] == "finpulse_data_validation"
    assert saved_report["status"] == "success"
    assert saved_report["transactions"] == 100
    assert "generated_at" in saved_report
