from importlib.metadata import version

from finpulse.config import PROJECT_NAME, PROJECT_VERSION


def test_project_name():
    assert PROJECT_NAME == "FinPulse Fraud Detection ML Platform"


def test_project_version():
    assert PROJECT_VERSION == version("finpulse-fraud-ml-platform")
