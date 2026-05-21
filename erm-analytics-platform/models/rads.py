"""Risk Appetite Deviation Score (RADS) model.

Binary OOA classification — "in appetite" vs. "out of appetite" — is operationally
insufficient for remediation prioritization. Two risks both classified OOA may have
dramatically different severity: one barely exceeds its threshold, another is at the
theoretical maximum. Treating them identically misallocates remediation resources and
understates portfolio risk to senior leadership.

RADS replaces binary classification with a continuous severity measure normalized to
[0, 1], where 0 means the risk is within appetite and 1 represents the worst possible
breach given the appetite threshold. The normalization denominator is (25 - threshold),
which represents the maximum possible deviation space above the threshold — not the
maximum observed deviation. This makes scores comparable across categories with
different thresholds and stable over time regardless of portfolio composition.

The five severity tiers (Within Appetite, Minor, Moderate, Significant, Critical) are
designed to map to escalation and remediation response protocols. The tier boundaries
were calibrated so that a Critical breach requires immediate executive attention and
board-level reporting, while a Minor breach is managed within normal quarterly
remediation cycles.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)

# Appetite thresholds per risk category on the 1-25 inherent/residual scoring scale.
# These are the single source of truth imported by generators, derive.py, and tests.
# Thresholds reflect the firm's stated risk appetite — risks whose residual score
# exceeds the threshold are Out of Appetite (OOA) and require remediation plans.
APPETITE_THRESHOLDS: dict[str, int] = {
    "Operational": 10,
    "Technology": 10,
    "Regulatory/Compliance": 8,
    "Financial": 9,
    "Strategic": 11,
    "Third-Party": 9,
    "Conduct": 8,
    "Cybersecurity": 12,
}

RADS_TIERS: list[tuple[float, str]] = [
    (0.0, "Within Appetite"),
    (0.25, "Minor Breach"),
    (0.50, "Moderate Breach"),
    (0.75, "Significant Breach"),
    (1.01, "Critical Breach"),
]


@dataclass
class RADSSummary:
    """Portfolio-level RADS summary statistics."""

    tier_distribution: dict[str, int]
    tier_pct: dict[str, float]
    weighted_avg_rads: float
    total_risks: int
    ooa_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.ooa_count = self.total_risks - self.tier_distribution.get("Within Appetite", 0)

    def __str__(self) -> str:
        lines = ["Portfolio RADS Summary", "=" * 40]
        for tier, count in self.tier_distribution.items():
            pct = self.tier_pct.get(tier, 0.0)
            lines.append(f"  {tier:<22} {count:>4}  ({pct:>5.1f}%)")
        lines.append("-" * 40)
        lines.append(f"  Weighted Average RADS:  {self.weighted_avg_rads:.4f}")
        lines.append(f"  Total OOA Risks:        {self.ooa_count}")
        return "\n".join(lines)


def calculate_rads(residual_score: float, appetite_threshold: int) -> float:
    """Compute the Risk Appetite Deviation Score for a single risk.

    RADS normalizes the breach magnitude relative to the worst-case deviation
    space above the threshold. A score of 0 means the risk is within appetite
    (including exactly at the threshold). A score of 1 means the residual score
    is at the theoretical maximum (25), representing the most severe possible breach.

    Args:
        residual_score: The residual risk score (1–25 scale, likelihood × impact).
        appetite_threshold: The approved appetite threshold for this risk's category.

    Returns:
        RADS score in [0, 1]. Returns 0.0 for within-appetite risks.
    """
    deviation = residual_score - appetite_threshold
    if deviation <= 0:
        return 0.0
    max_possible_deviation = 25 - appetite_threshold
    if max_possible_deviation <= 0:
        return 1.0
    return min(1.0, deviation / max_possible_deviation)


def get_rads_tier(rads_score: float) -> str:
    """Map a RADS score to its severity tier label.

    Tier boundaries:
        0.00       → Within Appetite
        0.00–0.25  → Minor Breach
        0.25–0.50  → Moderate Breach
        0.50–0.75  → Significant Breach
        0.75–1.00  → Critical Breach

    Args:
        rads_score: A RADS score from calculate_rads().

    Returns:
        One of: "Within Appetite", "Minor Breach", "Moderate Breach",
        "Significant Breach", "Critical Breach".
    """
    if rads_score <= 0.0:
        return "Within Appetite"
    if rads_score <= 0.25:
        return "Minor Breach"
    if rads_score <= 0.50:
        return "Moderate Breach"
    if rads_score <= 0.75:
        return "Significant Breach"
    return "Critical Breach"


def add_rads_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add rads_score and rads_tier columns to a risks DataFrame.

    Requires columns: residual_score, risk_category.
    Looks up appetite_threshold from APPETITE_THRESHOLDS using risk_category.

    Args:
        df: Risks DataFrame with residual_score and risk_category columns.

    Returns:
        DataFrame with rads_score and rads_tier columns appended.
    """
    df = df.copy()
    unknown = set(df["risk_category"].unique()) - set(APPETITE_THRESHOLDS)
    if unknown:
        logger.warning("Unknown risk categories — defaulting threshold to 10: %s", unknown)

    df["rads_score"] = df.apply(
        lambda r: calculate_rads(
            r["residual_score"],
            APPETITE_THRESHOLDS.get(r["risk_category"], 10),
        ),
        axis=1,
    )
    df["rads_tier"] = df["rads_score"].map(get_rads_tier)
    logger.debug("Added rads_score and rads_tier to %d rows", len(df))
    return df


def portfolio_rads_summary(df: pd.DataFrame) -> RADSSummary:
    """Compute portfolio-level RADS statistics.

    Args:
        df: Risks DataFrame. Must contain rads_score and rads_tier columns;
            call add_rads_columns() first if they are absent.

    Returns:
        RADSSummary with tier distribution, percentages, and weighted average.
    """
    if "rads_score" not in df.columns or "rads_tier" not in df.columns:
        df = add_rads_columns(df)

    tier_order = [t[1] for t in RADS_TIERS[:-1]] + ["Critical Breach"]
    total = len(df)

    counts = df["rads_tier"].value_counts()
    distribution = {tier: int(counts.get(tier, 0)) for tier in tier_order}
    pct = {tier: round(100.0 * n / total, 1) if total > 0 else 0.0 for tier, n in distribution.items()}
    weighted_avg = float(df["rads_score"].mean()) if total > 0 else 0.0

    return RADSSummary(
        tier_distribution=distribution,
        tier_pct=pct,
        weighted_avg_rads=round(weighted_avg, 4),
        total_risks=total,
    )
