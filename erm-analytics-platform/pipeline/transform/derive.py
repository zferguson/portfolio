"""Derived field computation for risk and action plan records.

Derived fields MUST be computed downstream (in this pipeline layer) rather than
accepted as self-reported values from submitters. There are three reasons for this:

- **Integrity**: Self-reported scores can be gamed if the system accepts
  score × threshold = status directly from submitters. Deriving scores from raw
  components (likelihood × impact) ensures the computation is controlled by the
  analytics layer, not the submitter.

- **Consistency**: A single appetite threshold lookup (from
  models.rads.APPETITE_THRESHOLDS) ensures that all OOA flags use the same source
  of truth, regardless of when or how records were submitted.

- **Auditability**: When derived fields are computed in the pipeline, changes to
  threshold values or scoring formulas are reflected automatically on the next
  pipeline run. Self-reported derived values require manual correction when
  business rules change.
"""
from __future__ import annotations

import logging

import pandas as pd

from models.rads import APPETITE_THRESHOLDS

logger = logging.getLogger(__name__)


def add_derived_risk_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute all derived risk fields from raw components.

    Args:
        df: Cleaned risks DataFrame with inherent_likelihood, inherent_impact,
            residual_likelihood, residual_impact, risk_category, and last_assessed_date.

    Returns:
        DataFrame with added/overwritten derived columns:
            inherent_score, residual_score, ooa_flag,
            days_since_assessed, staleness_flag.
    """
    df = df.copy()

    # Recompute scores from raw components — never trust self-reported scores
    df["inherent_score"] = df["inherent_likelihood"] * df["inherent_impact"]
    df["residual_score"] = df["residual_likelihood"] * df["residual_impact"]

    # OOA flag: residual score exceeds the appetite threshold for the risk category
    appetite = df["risk_category"].map(APPETITE_THRESHOLDS)
    df["ooa_flag"] = df["residual_score"] > appetite

    ooa_count = df["ooa_flag"].sum()
    logger.info(
        "add_derived_risk_fields: %d/%d risks are out-of-appetite (OOA)",
        ooa_count,
        len(df),
    )

    # Staleness: how many days since the risk was last assessed
    df["days_since_assessed"] = (
        pd.Timestamp.today() - df["last_assessed_date"]
    ).dt.days
    df["staleness_flag"] = df["days_since_assessed"] > 90

    stale_count = df["staleness_flag"].sum()
    logger.info(
        "add_derived_risk_fields: %d/%d risks are stale (>90 days since last assessment)",
        stale_count,
        len(df),
    )

    return df


def add_derived_action_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute all derived action plan fields from raw components.

    Args:
        df: Cleaned action plans DataFrame with due_date and status columns.

    Returns:
        DataFrame with added/overwritten derived columns:
            action_plan_overdue_flag, days_overdue.
    """
    df = df.copy()

    today = pd.Timestamp.today().normalize()

    # Overdue: past due date and not in a terminal status
    df["action_plan_overdue_flag"] = (df["due_date"] < today) & (
        ~df["status"].isin(["Completed", "Cancelled"])
    )

    # Days overdue: positive integer for overdue items, 0 otherwise
    raw_days = (today - df["due_date"]).dt.days
    df["days_overdue"] = raw_days.where(df["action_plan_overdue_flag"], other=0).clip(lower=0)

    overdue_count = df["action_plan_overdue_flag"].sum()
    logger.info(
        "add_derived_action_fields: %d/%d action plans are overdue",
        overdue_count,
        len(df),
    )

    return df
