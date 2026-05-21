"""Risk appetite alignment metrics.

NOTE: ooa_rate (OOA count / total risks) is intentionally excluded from this module
as a top-level KRI. The denominator reflects inventory comprehensiveness — the number
of risks formally documented in the GRC system — not the firm's actual risk exposure.
A firm that diligently documents 50 low-severity risks will show a higher OOA rate
than a firm that documents only 10 severe risks, even if the first firm is better
managed. This makes ooa_rate misleading for ELT reporting and gameable by
manipulating what gets documented. Use ooa_count for absolute monitoring and
ooa_by_category for actionable segmentation.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def ooa_count(df: pd.DataFrame) -> int:
    """Total count of Out-of-Appetite risks in the portfolio."""
    return int(df["ooa_flag"].sum())


def ooa_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """OOA risk count per risk category, sorted descending.

    Returns:
        DataFrame with columns: risk_category, ooa_count, total_risks, ooa_pct.
    """
    grouped = (
        df.groupby("risk_category")
        .agg(
            ooa_count=("ooa_flag", "sum"),
            total_risks=("risk_id", "count"),
        )
        .reset_index()
    )
    grouped["ooa_pct"] = (grouped["ooa_count"] / grouped["total_risks"]).round(3)
    return grouped.sort_values("ooa_count", ascending=False).reset_index(drop=True)


def ooa_by_department(df: pd.DataFrame) -> pd.DataFrame:
    """OOA risk count per department, sorted descending.

    Returns:
        DataFrame with columns: department, ooa_count, total_risks, ooa_pct.
    """
    grouped = (
        df.groupby("department")
        .agg(
            ooa_count=("ooa_flag", "sum"),
            total_risks=("risk_id", "count"),
        )
        .reset_index()
    )
    grouped["ooa_pct"] = (grouped["ooa_count"] / grouped["total_risks"]).round(3)
    return grouped.sort_values("ooa_count", ascending=False).reset_index(drop=True)


def ooa_persistence(df: pd.DataFrame, days_threshold: int = 60) -> pd.DataFrame:
    """OOA risks that have persisted beyond days_threshold days.

    A risk is considered persistently OOA if it is currently out of appetite
    and its last assessment (which confirmed OOA status) is older than
    days_threshold days, indicating the OOA condition is not newly discovered.

    Args:
        df: Risks DataFrame with ooa_flag and days_since_assessed columns.
        days_threshold: Minimum days since assessment for a risk to be considered persistent.

    Returns:
        DataFrame of persistent OOA risks with days_since_assessed column.
    """
    required = {"ooa_flag", "days_since_assessed"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"Missing required columns for ooa_persistence: {missing}")

    persistent = df[df["ooa_flag"] & (df["days_since_assessed"] >= days_threshold)].copy()
    logger.info(
        "ooa_persistence: %d risks OOA for >%d days", len(persistent), days_threshold
    )
    return persistent.sort_values("days_since_assessed", ascending=False).reset_index(drop=True)
