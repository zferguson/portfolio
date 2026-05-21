"""Action plan aging and overdue metrics."""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

HIGH_SEVERITY_THRESHOLD = 12  # residual_score >= this is "high severity"


def overdue_actions(df: pd.DataFrame) -> pd.DataFrame:
    """All overdue action plans (status Overdue or past-due Open/In Progress)."""
    return df[df["action_plan_overdue_flag"]].copy().reset_index(drop=True)


def overdue_by_priority(df: pd.DataFrame) -> pd.DataFrame:
    """Overdue action plan count by priority tier.

    Returns:
        DataFrame with columns: priority, overdue_count, sorted High → Medium → Low.
    """
    overdue = overdue_actions(df)
    counts = overdue.groupby("priority").size().reset_index(name="overdue_count")
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    counts["_order"] = counts["priority"].map(priority_order).fillna(9)
    return counts.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def avg_days_overdue(df: pd.DataFrame, priority: str | None = None) -> float:
    """Average days overdue across overdue action plans.

    Args:
        df: Action plans DataFrame with days_overdue column.
        priority: If provided, filter to this priority tier ("High", "Medium", "Low").

    Returns:
        Average days overdue. Returns 0.0 if no overdue plans match the filter.
    """
    overdue = overdue_actions(df)
    if priority is not None:
        overdue = overdue[overdue["priority"] == priority]
    if overdue.empty:
        return 0.0
    return float(overdue["days_overdue"].mean())


def aging_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of overdue action plans across aging buckets.

    Returns:
        DataFrame with columns: bucket, count, pct.
    """
    overdue = overdue_actions(df)
    if overdue.empty:
        return pd.DataFrame(columns=["bucket", "count", "pct"])

    bins = [0, 30, 60, 90, float("inf")]
    labels = ["0–30 days", "31–60 days", "61–90 days", "90+ days"]
    overdue = overdue.copy()
    overdue["bucket"] = pd.cut(overdue["days_overdue"], bins=bins, labels=labels, right=True)
    counts = overdue["bucket"].value_counts().reindex(labels, fill_value=0)
    result = pd.DataFrame({"bucket": counts.index, "count": counts.values})
    result["pct"] = (result["count"] / result["count"].sum()).round(3)
    return result


def high_severity_overdue_rate(actions_df: pd.DataFrame, risks_df: pd.DataFrame) -> float:
    """Fraction of high-severity risks with at least one overdue action plan.

    High severity is defined as residual_score >= HIGH_SEVERITY_THRESHOLD (12).

    Args:
        actions_df: Action plans DataFrame.
        risks_df: Risks DataFrame with residual_score.

    Returns:
        Rate in [0, 1]. Returns 0.0 if no high-severity risks exist.
    """
    high_sev = risks_df[risks_df["residual_score"] >= HIGH_SEVERITY_THRESHOLD]
    if high_sev.empty:
        return 0.0

    overdue = overdue_actions(actions_df)
    high_sev_risk_ids = set(high_sev["risk_id"].tolist())
    overdue_high_sev_ids = set(
        overdue[overdue["risk_id"].isin(high_sev_risk_ids)]["risk_id"].tolist()
    )
    rate = len(overdue_high_sev_ids) / len(high_sev_risk_ids)
    logger.debug(
        "high_severity_overdue_rate: %d/%d high-severity risks have overdue actions (%.1f%%)",
        len(overdue_high_sev_ids), len(high_sev_risk_ids), rate * 100,
    )
    return round(rate, 4)
