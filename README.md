# anomalyts

**Lightweight anomaly detection for infrastructure time series data.**

[![CI](https://github.com/cwccie/anomalyts/actions/workflows/ci.yml/badge.svg)](https://github.com/cwccie/anomalyts/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Problem

Infrastructure monitoring generates massive volumes of time series data — CPU usage, memory pressure, network throughput, disk I/O, request latency. Identifying anomalies in this data is critical for reliability engineering, but most anomaly detection libraries are either too heavyweight (scikit-learn pipelines, deep learning) or too generic (no support for maintenance windows, infrastructure-specific patterns).

**anomalyts** provides a clean, focused API for infrastructure teams:

- Multiple detection methods with a unified interface
- Maintenance window masking (exclude planned downtime from detection)
- Consensus voting across methods to reduce false positives
- CLI for quick analysis of CSV exports from monitoring tools
- Zero heavy dependencies — built on numpy, pandas, and scipy only

## Installation

```bash
pip install anomalyts
```

Or install from source:

```bash
git clone https://github.com/cwccie/anomalyts.git
cd anomalyts
pip install -e ".[dev]"
```

## Quick Start

```python
import pandas as pd
from anomalyts import AnomalyDetector

# Load your time series data
series = pd.Series([100, 101, 99, 102, 98, 500, 100, 99, 101, 100])

# Create a detector
detector = AnomalyDetector(series)

# Detect anomalies using Z-score
result = detector.detect(method="zscore", threshold=2.0)
print(f"Found {result.count} anomalies")
print(f"Anomaly indices: {result.anomaly_indices}")
print(f"Anomaly scores: {result.scores}")

# Run all methods and get consensus
consensus = detector.detect_all(min_agreement=2)
print(f"Consensus anomalies: {consensus.count}")
```

## Detection Methods

| Method | Description | Best For | Key Parameter |
|--------|-------------|----------|---------------|
| `zscore` | Global Z-score (distance from mean in std devs) | Stationary data, global outliers | `threshold` (default: 3.0) |
| `iqr` | Interquartile Range fences | Robust to skewed distributions | `multiplier` (default: 1.5) |
| `rolling_zscore` | Rolling window Z-score | Non-stationary data, local anomalies | `window`, `threshold` |
| `percentile` | Extreme percentile thresholds | Distribution-free detection | `lower_percentile`, `upper_percentile` |
| `seasonal` | Seasonal decomposition residuals | Periodic data (daily/weekly patterns) | `period`, `threshold` |

### Method Examples

```python
# Z-score: flag points > 3 standard deviations from mean
result = detector.detect(method="zscore", threshold=3.0)

# IQR: flag points outside 1.5 * IQR fences
result = detector.detect(method="iqr", multiplier=1.5)

# Rolling Z-score: local anomalies using a 30-point window
result = detector.detect(method="rolling_zscore", window=30, threshold=3.0)

# Percentile: flag bottom 1% and top 1%
result = detector.detect(method="percentile", lower_percentile=1.0, upper_percentile=99.0)

# Seasonal: detect anomalies in data with a 24-hour period
result = detector.detect(method="seasonal", period=24, threshold=3.0)
```

## Maintenance Windows

Exclude planned downtime or known maintenance periods from anomaly detection:

```python
from datetime import datetime
from anomalyts import AnomalyDetector, MaintenanceWindowManager

# Define maintenance windows
maint = MaintenanceWindowManager([
    (datetime(2025, 1, 15, 2, 0), datetime(2025, 1, 15, 4, 0)),   # Server patching
    (datetime(2025, 1, 22, 1, 0), datetime(2025, 1, 22, 3, 0)),   # DB migration
])

# Pass to detector — maintenance periods are automatically masked
detector = AnomalyDetector(series, maintenance=maint)
result = detector.detect(method="zscore")
# Spikes during maintenance windows won't be flagged as anomalies

# You can also use the manager standalone
maint.is_maintenance(datetime(2025, 1, 15, 3, 0))  # True
masked_series = maint.mask_series(series, fill="nan")
```

## Consensus Voting

Reduce false positives by requiring multiple methods to agree:

```python
detector = AnomalyDetector(series)

# Require at least 2 of 4 methods to agree
consensus = detector.detect_all(min_agreement=2)

print(f"Methods used: {consensus.methods}")
print(f"Vote counts per point: {consensus.vote_counts}")
print(f"Consensus anomalies: {consensus.count}")

# Get detailed per-method results
for result in consensus.individual_results:
    print(f"  {result.method}: {result.count} anomalies")

# Export as DataFrame
df = consensus.to_dataframe()
```

## CLI Usage

```bash
# Detect anomalies in a CSV file
anomalyts detect data.csv --method zscore --threshold 3.0

# Specify a column and output format
anomalyts detect data.csv --column cpu_usage --method iqr --output results.json

# Parse dates from index column
anomalyts detect data.csv --index-col timestamp --parse-dates --method rolling_zscore

# Run consensus across all methods
anomalyts consensus data.csv --min-agreement 2

# Verbose output
anomalyts -v detect data.csv --method seasonal
```

## Results API

Every detection returns an `AnomalyResult` with a rich API:

```python
result = detector.detect(method="zscore")

# Properties
result.count          # Number of anomalies
result.fraction       # Anomaly rate (0.0 to 1.0)
result.anomaly_indices  # Integer positions of anomalies
result.anomalies      # Boolean mask array
result.scores         # Numeric anomaly scores

# Export
result.summary()       # Dict summary
result.to_series()     # Boolean pandas Series
result.to_dataframe()  # DataFrame with anomaly + score columns

# Serialization
from anomalyts.serializers import result_to_json, result_to_csv
result_to_json(result, path="results.json")
result_to_csv(result, path="results.csv")
```

## Docker

```bash
docker build -t anomalyts .
docker run anomalyts detect /data/metrics.csv --method zscore
```

## Development

```bash
git clone https://github.com/cwccie/anomalyts.git
cd anomalyts
pip install -e ".[dev]"

# Run tests
pytest -v --cov=anomalyts

# Lint
ruff check src/ tests/
```

## License

MIT License. Copyright 2026 Corey Wade.
