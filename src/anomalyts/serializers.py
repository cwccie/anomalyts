"""Serialization utilities for anomaly detection results."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Union

import pandas as pd

from anomalyts.result import AnomalyResult, ConsensusResult

logger = logging.getLogger(__name__)


def result_to_json(
    result: Union[AnomalyResult, ConsensusResult],
    path: Union[str, Path, None] = None,
    indent: int = 2,
) -> str:
    """Serialize an AnomalyResult or ConsensusResult to JSON.

    Args:
        result: The result to serialize.
        path: Optional file path to write to.
        indent: JSON indentation level.

    Returns:
        JSON string.
    """
    data = result.summary()
    # Add anomaly indices for AnomalyResult
    if isinstance(result, AnomalyResult):
        data["anomaly_indices"] = result.anomaly_indices.tolist()
        if result.index is not None:
            data["anomaly_timestamps"] = [
                str(result.index[i]) for i in result.anomaly_indices
            ]
    elif isinstance(result, ConsensusResult):
        import numpy as np

        data["consensus_anomaly_indices"] = list(
            int(i) for i in np.where(result.consensus_anomalies)[0]
        )

    json_str = json.dumps(data, indent=indent, default=str)

    if path is not None:
        path = Path(path)
        path.write_text(json_str, encoding="utf-8")
        logger.info("Results written to %s", path)

    return json_str


def result_to_csv(
    result: Union[AnomalyResult, ConsensusResult],
    path: Union[str, Path],
) -> None:
    """Serialize results to a CSV file.

    Args:
        result: The result to serialize.
        path: File path to write to.
    """
    df = result.to_dataframe()
    df.to_csv(path)
    logger.info("Results written to %s (%d rows)", path, len(df))


def result_to_dataframe(
    result: Union[AnomalyResult, ConsensusResult],
) -> pd.DataFrame:
    """Convert a result to a pandas DataFrame.

    Args:
        result: The result to convert.

    Returns:
        DataFrame with result data.
    """
    return result.to_dataframe()
