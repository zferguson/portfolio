"""Assessment freshness and scoring drift metrics."""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_STALENESS_THRESHOLD = 90  # days


def stale_assessments(df: pd.DataFrame, threshold_days: int = DEFAULT_STALENESS_THRESHOLD) -> pd.DataFrame:
    """Risks whose most recent assessment exceeds threshold_days days ago.

    Args:
        df: Risks DataFrame with days_since_assessed column.
        threshold_days: Number of days after which a risk is considered stale.

    Returns:
        Filtered DataFrame of stale risks.
    """
    return df[df["days_since_assessed"] > threshold_days].copy().reset_index(drop=True)


def staleness_rate(df: pd.DataFrame, threshold_days: int = DEFAULT_STALENESS_THRESHOLD) -> float:
    """Fraction of risks exceeding the staleness threshold.

    Returns:
        Rate in [0, 1].
    """
    if df.empty:
        return 0.0
    stale_count = (df["days_since_assessed"] > threshold_days).sum()
    rate = float(stale_count / len(df))
    logger.debug("Staleness rate (>%d days): %.1f%%", threshold_days, rate * 100)
    return round(rate, 4)


def freshness_by_department(df: pd.DataFrame, threshold_days: int = DEFAULT_STALENESS_THRESHOLD) -> pd.DataFrame:
    """Assessment staleness rate per department.

    Returns:
        DataFrame with columns: department, total_risks, stale_count, staleness_rate,
        sorted by staleness_rate descending.
    """
    result = (
        df.groupby("department")
        .agg(
            total_risks=("risk_id", "count"),
            stale_count=("staleness_flag", "sum"),
        )
        .reset_index()
    )
    result["staleness_rate"] = (result["stale_count"] / result["total_risks"]).round(3)
    return result.sort_values("staleness_rate", ascending=False).reset_index(drop=True)


def scoring_drift(assessments_df: pd.DataFrame) -> pd.DataFrame:
    """Compute scoring drift per risk between earliest and most recent assessment.

    Drift is the delta in residual_score between the first and most recent
    assessments. Positive drift means risk has worsened; negative means improved.

    Args:
        assessments_df: Assessments DataFrame with risk_id, assessment_date,
                        residual_score columns.

    Returns:
        DataFrame with columns: risk_id, first_assessment_date, latest_assessment_date,
        first_residual_score, latest_residual_score, drift (latest - first),
        n_assessments. Sorted by abs(drift) descending.
    """
    sorted_df = assessments_df.sort_values(["risk_id", "assessment_date"])
    first = sorted_df.groupby("risk_id").first().reset_index()[
        ["risk_id", "assessment_date", "residual_score"]
    ].rename(columns={"assessment_date": "first_assessment_date", "residual_score": "first_residual_score"})

    latest = sorted_df.groupby("risk_id").last().reset_index()[
        ["risk_id", "assessment_date", "residual_score"]
    ].rename(columns={"assessment_date": "latest_assessment_date", "residual_score": "latest_residual_score"})

    counts = sorted_df.groupby("risk_id").size().reset_index(name="n_assessments")

    result = first.merge(latest, on="risk_id").merge(counts, on="risk_id")
    result["drift"] = result["latest_residual_score"] - result["first_residual_score"]

    return result.sort_values("drift", key=abs, ascending=False).reset_index(drop=True)
