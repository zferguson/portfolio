"""Risk concentration metrics.

All concentration metrics enforce a minimum segment population of 5 records.
Segments with fewer than 5 records are suppressed with a logged warning. This
prevents misleading conclusions from statistically thin segments — a department
with 2 risks and 1 OOA shows 50% OOA, which looks alarming but is meaningless.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

MIN_SEGMENT_SIZE = 5


def _filter_small_segments(
    df: pd.DataFrame, segment_col: str
) -> pd.DataFrame:
    """Remove segments with fewer than MIN_SEGMENT_SIZE records and warn."""
    counts = df.groupby(segment_col).size()
    small = counts[counts < MIN_SEGMENT_SIZE].index.tolist()
    if small:
        logger.warning(
            "Suppressing %d segments with <%d records from concentration analysis: %s",
            len(small), MIN_SEGMENT_SIZE, small,
        )
    return df[~df[segment_col].isin(small)]


def dept_severity_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot of department × RADS tier (count of risks).

    Requires rads_tier column. Call models.rads.add_rads_columns() first.

    Returns:
        Pivot DataFrame: rows=department, columns=RADS tier labels.
    """
    if "rads_tier" not in df.columns:
        raise ValueError("rads_tier column required. Call add_rads_columns() first.")

    df_filtered = _filter_small_segments(df, "department")
    tier_order = ["Within Appetite", "Minor Breach", "Moderate Breach", "Significant Breach", "Critical Breach"]

    pivot = df_filtered.pivot_table(
        index="department",
        columns="rads_tier",
        values="risk_id",
        aggfunc="count",
        fill_value=0,
    )
    # Reorder columns to tier order (include only present tiers)
    cols = [t for t in tier_order if t in pivot.columns]
    return pivot[cols].reset_index()


def owner_overdue_concentration(actions_df: pd.DataFrame) -> pd.DataFrame:
    """Overdue action plan count per owner, sorted descending.

    Segments with fewer than MIN_SEGMENT_SIZE total action plans are suppressed.

    Returns:
        DataFrame with columns: owner, overdue_count, total_count, overdue_rate.
    """
    df_filtered = _filter_small_segments(actions_df, "owner")
    overdue = df_filtered[df_filtered["action_plan_overdue_flag"]]

    total_per_owner = df_filtered.groupby("owner").size().reset_index(name="total_count")
    overdue_per_owner = overdue.groupby("owner").size().reset_index(name="overdue_count")

    result = total_per_owner.merge(overdue_per_owner, on="owner", how="left").fillna(0)
    result["overdue_count"] = result["overdue_count"].astype(int)
    result["overdue_rate"] = (result["overdue_count"] / result["total_count"]).round(3)

    return result.sort_values("overdue_count", ascending=False).reset_index(drop=True)


def category_ooa_concentration(df: pd.DataFrame) -> pd.DataFrame:
    """OOA count and rate per risk category.

    Segments with fewer than MIN_SEGMENT_SIZE risks are suppressed.

    Returns:
        DataFrame with columns: risk_category, ooa_count, total_risks, ooa_pct.
    """
    df_filtered = _filter_small_segments(df, "risk_category")
    result = (
        df_filtered.groupby("risk_category")
        .agg(ooa_count=("ooa_flag", "sum"), total_risks=("risk_id", "count"))
        .reset_index()
    )
    result["ooa_pct"] = (result["ooa_count"] / result["total_risks"]).round(3)
    return result.sort_values("ooa_count", ascending=False).reset_index(drop=True)
