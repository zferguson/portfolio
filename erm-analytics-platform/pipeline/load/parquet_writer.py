"""Parquet output writer for pipeline results."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_output_dir() -> Path:
    output_dir = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_parquet(
    df: pd.DataFrame,
    name: str,
    output_dir: Path | None = None,
    partition_cols: list[str] | None = None,
) -> Path:
    """Write a DataFrame to Parquet.

    Args:
        df: DataFrame to write.
        name: Base filename (without .parquet extension).
        output_dir: Output directory. Defaults to OUTPUT_DIR env var or ./output/.
        partition_cols: Columns to partition by (Hive-style directory partitioning).

    Returns:
        Path to the written file or directory.
    """
    if output_dir is None:
        output_dir = get_output_dir()

    path = output_dir / f"{name}.parquet"
    table = pa.Table.from_pandas(df, preserve_index=False)

    if partition_cols:
        pq.write_to_dataset(table, root_path=str(path), partition_cols=partition_cols)
        logger.info("Wrote %d rows to %s (partitioned by %s)", len(df), path, partition_cols)
    else:
        pq.write_table(table, str(path))
        logger.info("Wrote %d rows to %s", len(df), path)

    return path
