# FinPulse ML Engineering Project — Agent Instructions

## Project Overview

FinPulse is an educational, production-style fraud detection
platform built using synthetic financial transaction data.

The project covers data engineering, machine learning,
real-time inference, MLOps, and cloud deployment.

## Development Environment

- Python 3.12
- Ubuntu 24.04 through WSL2
- Docker and Docker Compose
- Git and GitHub
- VS Code

## Engineering Principles

1. Prefer simple, maintainable solutions.
2. Follow Python best practices.
3. Use type hints and docstrings where appropriate.
4. Write modular, reusable code.
5. Avoid unnecessary dependencies.
6. Never hardcode credentials or secrets.
7. Do not introduce data leakage into ML pipelines.
8. Maintain reproducible data processing and training.
9. Add automated tests for new functionality.
10. Do not modify unrelated files.

## AI-Assisted Development Rules

- Explain the implementation approach before making changes.
- Make small, reviewable changes.
- Explain important architectural decisions.
- Do not introduce new infrastructure without explaining why.
- Do not automatically commit or push changes.
- Do not deploy cloud resources without explicit approval.
- Ask before destructive operations.
- Never claim tests passed unless they were actually executed.

## Testing

Run the following commands when relevant:

python -m pytest -v

python -m ruff check src/ tests/

python -m ruff format --check src/ tests/

## Architecture

Planned technologies include:

- Kafka for event streaming.
- Spark for batch transformations.
- Flink for stateful stream processing.
- S3 and MinIO for data storage.
- Databricks for managed data engineering.
- MLflow for experiment tracking.
- FastAPI for model serving.
- Redis for online features.
- Airflow for orchestration.
- Docker for containerization.
- AWS for cloud deployment.

Technology choices must be justified by project requirements.

## Learning Objectives

The repository owner is learning ML Engineering.

When implementing unfamiliar concepts:

1. Explain what problem the component solves.
2. Explain why the selected approach is appropriate.
3. Describe important alternatives.
4. Explain how the implementation works.
5. Provide commands for verifying correctness.
6. Highlight potential failure scenarios.

Avoid generating large amounts of unexplained code.