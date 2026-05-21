"""Scoring calibration audit for the ERM risk inventory.

GRC scoring is inconsistently calibrated across departments in practice. This module
detects three calibration failure patterns:

1. Score compression: >60% of records in a department share the same inherent_impact
   value, indicating assessors are anchoring to a default value rather than
   differentiating risk severity.

2. Cross-department inconsistency: The same risk category is scored materially
   differently (>1.0 point on mean inherent_impact) across departments, indicating
   a lack of shared calibration standards.

3. Score staleness: >30% of risk scores are older than the 90-day reassessment
   cycle, making the inventory unreliable as a basis for KRI computation.

When calibration fails, ratio-dependent metrics (RADS scores, relative scoring
comparisons) are flagged as unreliable. The pipeline continues, but downstream
consumers must treat these metrics with caution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)

COMPRESSION_THRESHOLD = 0.60    # >60% same value = compression
CROSS_DEPT_DELTA_THRESHOLD = 1.0  # >1.0 mean point gap between departments
STALENESS_THRESHOLD = 0.30       # >30% stale scores = flag


@dataclass
class CalibrationFinding:
    check_name: str
    severity: str  # "WARNING" or "INFO"
    description: str
    affected_segments: list[str]


@dataclass
class CalibrationReport:
    findings: list[CalibrationFinding] = field(default_factory=list)
    passed: bool = True
    checked_at: datetime = field(default_factory=datetime.now)
    risks_evaluated: int = 0

    def add_finding(self, finding: CalibrationFinding) -> None:
        self.findings.append(finding)
        if finding.severity == "WARNING":
            self.passed = False

    def to_markdown(self) -> str:
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        lines = [
            "# Scoring Calibration Audit Report",
            "",
            f"**Generated:** {self.checked_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Risks Evaluated:** {self.risks_evaluated}",
            f"**Overall Status:** {status}",
            "",
        ]
        if not self.findings:
            lines.append("No calibration issues detected.")
        else:
            lines.append("## Findings")
            for f in self.findings:
                lines.append(f"\n### {f.check_name} [{f.severity}]")
                lines.append(f.description)
                if f.affected_segments:
                    lines.append(f"\n**Affected segments:** {', '.join(f.affected_segments)}")
        if not self.passed:
            lines.append(
                "\n---\n> ⚠️ Calibration failed. Ratio-dependent metrics "
                "(RADS scores, cross-category comparisons) may be unreliable. "
                "Interpret with caution."
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_markdown()


def run_calibration_audit(risks_df: pd.DataFrame) -> CalibrationReport:
    """Run all three calibration checks against the risk inventory DataFrame.

    Expected columns:
        - department (str): Owning department for each risk record.
        - inherent_impact (float): Raw inherent impact score.
        - risk_category (str): Risk taxonomy category.
        - days_since_assessed (int/float) OR last_assessed_date (date/datetime):
          Age of the risk assessment. If days_since_assessed is absent it is
          computed from last_assessed_date relative to today.

    Returns:
        CalibrationReport with all findings populated and passed flag set.
    """
    report = CalibrationReport(risks_evaluated=len(risks_df))

    # ------------------------------------------------------------------
    # Check 1: Score compression per department
    # ------------------------------------------------------------------
    if "department" in risks_df.columns and "inherent_impact" in risks_df.columns:
        compressed_depts: list[str] = []
        for dept, group in risks_df.groupby("department"):
            if group.empty:
                continue
            mode_values = group["inherent_impact"].mode()
            if mode_values.empty:
                continue
            mode_val = mode_values.iloc[0]
            mode_fraction = (group["inherent_impact"] == mode_val).mean()
            if mode_fraction > COMPRESSION_THRESHOLD:
                compressed_depts.append(
                    f"{dept} ({mode_fraction:.0%} share value {mode_val})"
                )

        if compressed_depts:
            report.add_finding(CalibrationFinding(
                check_name="Score Compression",
                severity="WARNING",
                description=(
                    f"One or more departments have more than {COMPRESSION_THRESHOLD:.0%} of their "
                    "inherent_impact records sharing the same value. This indicates assessors are "
                    "anchoring to a default score rather than differentiating risk severity."
                ),
                affected_segments=compressed_depts,
            ))
        else:
            report.add_finding(CalibrationFinding(
                check_name="Score Compression",
                severity="INFO",
                description="No departments exceeded the score compression threshold.",
                affected_segments=[],
            ))
    else:
        logger.warning(
            "Skipping compression check — required columns 'department' and/or "
            "'inherent_impact' not found in DataFrame."
        )

    # ------------------------------------------------------------------
    # Check 2: Cross-department inconsistency per risk category
    # ------------------------------------------------------------------
    required_cols_2 = {"department", "inherent_impact", "risk_category"}
    if required_cols_2.issubset(risks_df.columns):
        inconsistent_categories: list[str] = []
        dept_cat_means = (
            risks_df.groupby(["risk_category", "department"])["inherent_impact"]
            .mean()
            .reset_index()
        )
        for category, group in dept_cat_means.groupby("risk_category"):
            if len(group) < 2:
                # Only one department — no cross-department comparison possible
                continue
            delta = group["inherent_impact"].max() - group["inherent_impact"].min()
            if delta > CROSS_DEPT_DELTA_THRESHOLD:
                inconsistent_categories.append(
                    f"{category} (max gap: {delta:.2f} points)"
                )

        if inconsistent_categories:
            report.add_finding(CalibrationFinding(
                check_name="Cross-Department Inconsistency",
                severity="WARNING",
                description=(
                    f"One or more risk categories show a mean inherent_impact gap greater than "
                    f"{CROSS_DEPT_DELTA_THRESHOLD:.1f} points between departments. This indicates "
                    "a lack of shared calibration standards across the organization."
                ),
                affected_segments=inconsistent_categories,
            ))
        else:
            report.add_finding(CalibrationFinding(
                check_name="Cross-Department Inconsistency",
                severity="INFO",
                description="No risk categories exceeded the cross-department delta threshold.",
                affected_segments=[],
            ))
    else:
        missing = required_cols_2 - set(risks_df.columns)
        logger.warning(
            "Skipping cross-department check — required columns missing: %s",
            ", ".join(sorted(missing)),
        )

    # ------------------------------------------------------------------
    # Check 3: Score staleness
    # ------------------------------------------------------------------
    staleness_col_available = False
    working_df = risks_df.copy()

    if "days_since_assessed" in working_df.columns:
        staleness_col_available = True
    elif "last_assessed_date" in working_df.columns:
        today = datetime.now().date()
        working_df["days_since_assessed"] = (
            pd.to_datetime(working_df["last_assessed_date"])
            .dt.date
            .apply(lambda d: (today - d).days)
        )
        staleness_col_available = True
    else:
        logger.warning(
            "Skipping staleness check — neither 'days_since_assessed' nor "
            "'last_assessed_date' column found in DataFrame."
        )

    if staleness_col_available:
        stale_rate = (working_df["days_since_assessed"] > 90).mean()
        if stale_rate > STALENESS_THRESHOLD:
            report.add_finding(CalibrationFinding(
                check_name="Score Staleness",
                severity="WARNING",
                description=(
                    f"{stale_rate:.1%} of risk scores are older than the 90-day reassessment cycle "
                    f"(threshold: {STALENESS_THRESHOLD:.0%}). The risk inventory no longer reliably "
                    "reflects current conditions; KRI metrics computed from stale scores are unreliable."
                ),
                affected_segments=[],
            ))
        else:
            report.add_finding(CalibrationFinding(
                check_name="Score Staleness",
                severity="INFO",
                description=(
                    f"{stale_rate:.1%} of risk scores are older than 90 days — within the acceptable "
                    f"threshold of {STALENESS_THRESHOLD:.0%}."
                ),
                affected_segments=[],
            ))

    # ------------------------------------------------------------------
    # Final logging
    # ------------------------------------------------------------------
    if not report.passed:
        logger.warning(
            "Calibration audit FAILED — ratio-dependent metrics are unreliable. "
            "See findings for details."
        )
    else:
        logger.info(
            "Calibration audit passed — %d risks evaluated, no WARNING-level findings.",
            report.risks_evaluated,
        )

    return report
