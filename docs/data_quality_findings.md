# FinPulse Data Quality Findings

## DQ-001: Fraud Report Timestamp Inconsistency

**Severity:** High

**Dataset:** fraud-reports.json.gz

### Observation

Of 15,000 fraud reports:

- 7,486 have timestamps earlier than their linked transactions.
- 7,514 have timestamps later than their linked transactions.
- No reports share the exact transaction timestamp.

### Root Cause

The original synthetic data generator assigns transaction
timestamps and fraud-report timestamps independently.

### ML Impact

Fraud-report timestamps cannot reliably establish when
fraud information became available.

This affects temporal feature engineering, delayed-label
handling, time-based training, and realistic model evaluation.

### Decision

- Preserve the original datasets unchanged.
- Do not treat report timestamps as reliable label-availability times.
- Do not use fraud-report outcomes as prediction-time features.
- Document assumptions when constructing supervised labels.
- Develop improved synthetic reporting delays in a later milestone.