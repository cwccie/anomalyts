"""Command-line interface for anomalyts."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import pandas as pd

from anomalyts.detector import AVAILABLE_METHODS, AnomalyDetector
from anomalyts.serializers import result_to_csv, result_to_json


@click.group()
@click.version_option(package_name="anomalyts")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
def main(verbose: bool) -> None:
    """anomalyts — Infrastructure time series anomaly detection."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@main.command()
@click.argument("csv_file", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--method",
    "-m",
    type=click.Choice(list(AVAILABLE_METHODS)),
    default="zscore",
    help="Detection method.",
)
@click.option("--threshold", "-t", type=float, default=3.0, help="Anomaly threshold.")
@click.option("--column", "-c", type=str, default=None, help="Column name to analyze.")
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Output file path (JSON or CSV based on extension).",
)
@click.option("--index-col", type=str, default=None, help="Column to use as index.")
@click.option("--parse-dates", is_flag=True, help="Parse the index as dates.")
def detect(
    csv_file: Path,
    method: str,
    threshold: float,
    column: str | None,
    output: Path | None,
    index_col: str | None,
    parse_dates: bool,
) -> None:
    """Detect anomalies in a CSV time series file.

    CSV_FILE is the path to the input CSV file.
    """

    # Read CSV
    read_kwargs: dict = {}
    if index_col is not None:
        read_kwargs["index_col"] = index_col
    if parse_dates:
        read_kwargs["parse_dates"] = True

    try:
        df = pd.read_csv(csv_file, **read_kwargs)
    except Exception as e:
        click.echo(f"Error reading {csv_file}: {e}", err=True)
        sys.exit(1)

    # Select column
    if column is not None:
        if column not in df.columns:
            click.echo(
                f"Column {column!r} not found. Available: {list(df.columns)}",
                err=True,
            )
            sys.exit(1)
        series = df[column]
    elif isinstance(df, pd.DataFrame):
        # Use first numeric column
        numeric_cols = df.select_dtypes(include="number").columns
        if len(numeric_cols) == 0:
            click.echo("No numeric columns found in the CSV.", err=True)
            sys.exit(1)
        series = df[numeric_cols[0]]
        if len(numeric_cols) > 1:
            click.echo(f"Using first numeric column: {numeric_cols[0]!r}")
    else:
        series = df

    # Build kwargs for detection
    detect_kwargs: dict = {}
    if method in ("zscore", "rolling_zscore", "seasonal"):
        detect_kwargs["threshold"] = threshold
    elif method == "iqr":
        detect_kwargs["multiplier"] = threshold
    elif method == "percentile":
        detect_kwargs["lower_percentile"] = threshold
        detect_kwargs["upper_percentile"] = 100.0 - threshold

    detector = AnomalyDetector(series)
    result = detector.detect(method=method, **detect_kwargs)

    # Output
    summary = result.summary()
    click.echo(f"Method:          {summary['method']}")
    click.echo(f"Total points:    {summary['total_points']}")
    click.echo(f"Anomalies:       {summary['anomaly_count']}")
    click.echo(f"Anomaly rate:    {summary['anomaly_fraction']:.4%}")

    if result.count > 0:
        click.echo(f"Anomaly indices: {result.anomaly_indices.tolist()}")

    if output is not None:
        ext = output.suffix.lower()
        if ext == ".json":
            result_to_json(result, path=output)
            click.echo(f"Results saved to {output}")
        elif ext == ".csv":
            result_to_csv(result, path=output)
            click.echo(f"Results saved to {output}")
        else:
            click.echo(f"Unknown output format {ext!r}. Use .json or .csv.", err=True)
            sys.exit(1)


@main.command()
@click.argument("csv_file", type=click.Path(exists=True, path_type=Path))
@click.option("--column", "-c", type=str, default=None, help="Column name to analyze.")
@click.option("--min-agreement", type=int, default=2, help="Minimum method agreement.")
@click.option("--index-col", type=str, default=None, help="Column to use as index.")
@click.option("--parse-dates", is_flag=True, help="Parse the index as dates.")
def consensus(
    csv_file: Path,
    column: str | None,
    min_agreement: int,
    index_col: str | None,
    parse_dates: bool,
) -> None:
    """Run all methods and report consensus anomalies."""

    read_kwargs: dict = {}
    if index_col is not None:
        read_kwargs["index_col"] = index_col
    if parse_dates:
        read_kwargs["parse_dates"] = True

    try:
        df = pd.read_csv(csv_file, **read_kwargs)
    except Exception as e:
        click.echo(f"Error reading {csv_file}: {e}", err=True)
        sys.exit(1)

    if column is not None:
        series = df[column]
    else:
        numeric_cols = df.select_dtypes(include="number").columns
        if len(numeric_cols) == 0:
            click.echo("No numeric columns found.", err=True)
            sys.exit(1)
        series = df[numeric_cols[0]]

    detector = AnomalyDetector(series)
    result = detector.detect_all(min_agreement=min_agreement)

    summary = result.summary()
    click.echo(f"Methods:             {summary['methods']}")
    click.echo(f"Min agreement:       {summary['min_agreement']}")
    click.echo(f"Total points:        {summary['total_points']}")
    click.echo(f"Consensus anomalies: {summary['consensus_anomaly_count']}")
    click.echo(f"Consensus rate:      {summary['consensus_anomaly_fraction']:.4%}")

    for method, m_summary in summary["per_method"].items():
        click.echo(f"  {method}: {m_summary['anomaly_count']} anomalies")
