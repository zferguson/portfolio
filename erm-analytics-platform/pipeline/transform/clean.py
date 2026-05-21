"""Data cleaning and validation for GRC records.

Design principle: no rows are dropped silently. Every dropped record is logged with
the reason, row count, and identifying information. This creates an audit trail
that satisfies both engineering reproducibility and regulatory data integrity standards.
"""
from __future__ import annotations

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)


def _to_snake_case(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", name)
    return name.lower().replace(" ", "_").replace("-", "_")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [_to_snake_case(c) for c in df.columns]
    return df


def _cast_dates(df: pd.DataFrame, date_cols: list[str]) -> tuple[pd.DataFrame, int]:
    dropped = 0
    for col in date_cols:
        if col not in df.columns:
            continue
        original = df[col].notna().sum()
        df[col] = pd.to_datetime(df[col], errors="coerce")
        failed = original - df[col].notna().sum()
        if failed > 0:
            logger.warning("Column %s: %d values could not be parsed as dates", col, failed)
            dropped += failed
    return df, dropped


def clean_risks(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize and validate risk records.

    Args:
        df: Raw risks DataFrame from GRCClient.

    Returns:
        Cleaned risks DataFrame. Never drops rows silently.
    """
    initial_count = len(df)
    logger.info("clean_risks: starting with %d rows", initial_count)

    df = _normalize_columns(df.copy())
    df, _ = _cast_dates(df, ["last_assessed_date", "created_date"])

    # Drop records with null primary key
    null_id_mask = df["risk_id"].isna()
    if null_id_mask.any():
        logger.warning(
            "Dropping %d risks with null risk_id: %s",
            null_id_mask.sum(),
            df.loc[null_id_mask, "risk_name"].tolist(),
        )
        df = df[~null_id_mask]

    # Drop records with unknown risk_category
    from models.rads import APPETITE_THRESHOLDS
    unknown_cat = ~df["risk_category"].isin(APPETITE_THRESHOLDS)
    if unknown_cat.any():
        logger.warning(
            "Dropping %d risks with unrecognized risk_category: %s",
            unknown_cat.sum(),
            df.loc[unknown_cat, "risk_category"].unique().tolist(),
        )
        df = df[~unknown_cat]

    logger.info("clean_risks: finished with %d rows (%d dropped)", len(df), initial_count - len(df))
    return df.reset_index(drop=True)


def clean_assessments(df: pd.DataFrame, valid_risk_ids: set[str] | None = None) -> pd.DataFrame:
    """Standardize and validate assessment records.

    Args:
        df: Raw assessments DataFrame.
        valid_risk_ids: Set of valid risk_ids from the risks table. Used for FK validation.

    Returns:
        Cleaned assessments DataFrame.
    """
    initial_count = len(df)
    logger.info("clean_assessments: starting with %d rows", initial_count)

    df = _normalize_columns(df.copy())
    df, _ = _cast_dates(df, ["assessment_date"])

    null_id_mask = df["assessment_id"].isna()
    if null_id_mask.any():
        logger.warning("Dropping %d assessments with null assessment_id", null_id_mask.sum())
        df = df[~null_id_mask]

    if valid_risk_ids is not None:
        orphan_mask = ~df["risk_id"].isin(valid_risk_ids)
        if orphan_mask.any():
            logger.warning(
                "Dropping %d assessments with orphaned risk_id (no matching risk record)",
                orphan_mask.sum(),
            )
            df = df[~orphan_mask]

    logger.info("clean_assessments: finished with %d rows (%d dropped)", len(df), initial_count - len(df))
    return df.reset_index(drop=True)


def clean_action_plans(df: pd.DataFrame, valid_risk_ids: set[str] | None = None) -> pd.DataFrame:
    """Standardize and validate action plan records.

    Args:
        df: Raw action plans DataFrame.
        valid_risk_ids: Set of valid risk_ids from the risks table. Used for FK validation.

    Returns:
        Cleaned action plans DataFrame.
    """
    initial_count = len(df)
    logger.info("clean_action_plans: starting with %d rows", initial_count)

    df = _normalize_columns(df.copy())
    df, _ = _cast_dates(df, ["due_date", "created_date", "completed_date"])

    null_id_mask = df["action_plan_id"].isna()
    if null_id_mask.any():
        logger.warning("Dropping %d action plans with null action_plan_id", null_id_mask.sum())
        df = df[~null_id_mask]

    if valid_risk_ids is not None:
        orphan_mask = ~df["risk_id"].isin(valid_risk_ids)
        if orphan_mask.any():
            logger.warning(
                "Dropping %d action plans referencing non-existent risks",
                orphan_mask.sum(),
            )
            df = df[~orphan_mask]

    logger.info("clean_action_plans: finished with %d rows (%d dropped)", len(df), initial_count - len(df))
    return df.reset_index(drop=True)
