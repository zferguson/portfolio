"""FINRA examination priority crosswalk.

Joins risk records to FINRA regulatory theme taxonomy using a two-pass matching
strategy: exact risk_category match first, then keyword scanning of risk_name.
This approach is implemented as a reference-table join rather than hardcoded
logic so that the taxonomy can be updated without modifying pipeline code.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def apply_finra_crosswalk(risks_df: pd.DataFrame, taxonomy_path: Path) -> pd.DataFrame:
    """Join risk records to FINRA regulatory theme taxonomy.

    Uses a two-pass matching strategy:
        Pass 1 — exact match on risk_category against the taxonomy's
                 risk_category_mapping column (which may be comma-separated).
        Pass 2 — for still-unmatched rows, keyword scan of risk_name.lower()
                 against the taxonomy's keywords column (comma-separated).
                 The subtheme with the most keyword hits wins.

    Unmatched risks receive finra_theme = "Unclassified" and
    finra_subtheme = "Unclassified".

    Args:
        risks_df: Cleaned (and optionally derived) risks DataFrame.
        taxonomy_path: Path to the FINRA theme taxonomy CSV file.

    Returns:
        Copy of risks_df with three new columns appended:
            finra_theme_id, finra_theme, finra_subtheme.
    """
    taxonomy = pd.read_csv(taxonomy_path)
    df = risks_df.copy()

    # Initialise output columns
    df["finra_theme_id"] = None
    df["finra_theme"] = "Unclassified"
    df["finra_subtheme"] = "Unclassified"

    unmatched_mask = pd.Series([True] * len(df), index=df.index)

    # ------------------------------------------------------------------
    # Pass 1 — exact risk_category match
    # ------------------------------------------------------------------
    for _, tax_row in taxonomy.iterrows():
        mapped_categories = [
            c.strip() for c in str(tax_row.get("risk_category_mapping", "")).split(",")
            if c.strip()
        ]
        if not mapped_categories:
            continue

        match_mask = unmatched_mask & df["risk_category"].isin(mapped_categories)
        if match_mask.any():
            df.loc[match_mask, "finra_theme_id"] = tax_row.get("finra_theme_id")
            df.loc[match_mask, "finra_theme"] = tax_row.get("finra_theme")
            df.loc[match_mask, "finra_subtheme"] = tax_row.get("finra_subtheme")
            unmatched_mask = unmatched_mask & ~match_mask

    # ------------------------------------------------------------------
    # Pass 2 — keyword scan of risk_name for remaining unmatched rows
    # ------------------------------------------------------------------
    if unmatched_mask.any():
        unmatched_idx = df.index[unmatched_mask]

        for idx in unmatched_idx:
            risk_name_lower = str(df.at[idx, "risk_name"]).lower()
            best_score = 0
            best_tax_row = None

            for _, tax_row in taxonomy.iterrows():
                keywords = [
                    kw.strip().lower()
                    for kw in str(tax_row.get("keywords", "")).split(",")
                    if kw.strip()
                ]
                if not keywords:
                    continue
                score = sum(1 for kw in keywords if kw in risk_name_lower)
                if score > best_score:
                    best_score = score
                    best_tax_row = tax_row

            if best_score > 0 and best_tax_row is not None:
                df.at[idx, "finra_theme_id"] = best_tax_row.get("finra_theme_id")
                df.at[idx, "finra_theme"] = best_tax_row.get("finra_theme")
                df.at[idx, "finra_subtheme"] = best_tax_row.get("finra_subtheme")
                unmatched_mask.at[idx] = False

    # ------------------------------------------------------------------
    # Summary logging
    # ------------------------------------------------------------------
    total = len(df)
    matched = total - unmatched_mask.sum()
    match_pct = 100.0 * matched / total if total > 0 else 0.0
    logger.info(
        "Crosswalk complete: %d/%d risks matched (%.1f%%)",
        matched,
        total,
        match_pct,
    )

    return df
