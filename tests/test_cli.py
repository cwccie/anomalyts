"""CLI smoke tests for anomalyts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from anomalyts.cli import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestCLI:
    """Test CLI commands."""

    def test_help(self, runner: CliRunner) -> None:
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "anomalyts" in result.output

    def test_detect_help(self, runner: CliRunner) -> None:
        result = runner.invoke(main, ["detect", "--help"])
        assert result.exit_code == 0
        assert "CSV_FILE" in result.output

    def test_detect_zscore(self, runner: CliRunner, csv_file: str) -> None:
        result = runner.invoke(
            main,
            ["detect", csv_file, "--method", "zscore", "--index-col", "timestamp", "--parse-dates"],
        )
        assert result.exit_code == 0
        assert "Anomalies:" in result.output

    def test_detect_iqr(self, runner: CliRunner, csv_file: str) -> None:
        result = runner.invoke(
            main,
            ["detect", csv_file, "--method", "iqr", "--index-col", "timestamp", "--parse-dates"],
        )
        assert result.exit_code == 0
        assert "Method:" in result.output

    def test_detect_no_dates(self, runner: CliRunner, csv_file_no_dates: str) -> None:
        result = runner.invoke(main, ["detect", csv_file_no_dates, "--method", "zscore"])
        assert result.exit_code == 0
        assert "Anomalies:" in result.output

    def test_detect_output_json(self, runner: CliRunner, csv_file: str, tmp_path) -> None:
        out = str(tmp_path / "result.json")
        result = runner.invoke(main, [
            "detect", csv_file,
            "--method", "zscore",
            "--index-col", "timestamp",
            "--parse-dates",
            "--output", out,
        ])
        assert result.exit_code == 0
        assert Path(out).exists()
        data = json.loads(Path(out).read_text())
        assert "method" in data
        assert "anomaly_count" in data

    def test_detect_output_csv(self, runner: CliRunner, csv_file: str, tmp_path) -> None:
        out = str(tmp_path / "result.csv")
        result = runner.invoke(main, [
            "detect", csv_file,
            "--method", "zscore",
            "--index-col", "timestamp",
            "--parse-dates",
            "--output", out,
        ])
        assert result.exit_code == 0
        assert Path(out).exists()

    def test_detect_with_column(self, runner: CliRunner, csv_file: str) -> None:
        result = runner.invoke(main, [
            "detect", csv_file,
            "--column", "cpu_usage",
            "--index-col", "timestamp",
            "--parse-dates",
        ])
        assert result.exit_code == 0

    def test_detect_invalid_column(self, runner: CliRunner, csv_file: str) -> None:
        result = runner.invoke(main, [
            "detect", csv_file,
            "--column", "nonexistent",
            "--index-col", "timestamp",
        ])
        assert result.exit_code != 0

    def test_consensus_command(self, runner: CliRunner, csv_file: str) -> None:
        result = runner.invoke(main, [
            "consensus", csv_file,
            "--index-col", "timestamp",
            "--parse-dates",
        ])
        assert result.exit_code == 0
        assert "Consensus anomalies:" in result.output

    def test_detect_nonexistent_file(self, runner: CliRunner) -> None:
        result = runner.invoke(main, ["detect", "/tmp/nonexistent_file.csv"])
        assert result.exit_code != 0
