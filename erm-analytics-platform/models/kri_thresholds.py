"""Key Risk Indicator (KRI) threshold definitions and evaluation logic.

KRI thresholds are hardcoded with documented rationale, not sourced from a
configuration file or user input. This is intentional: KRI boundaries represent
governance decisions made by the Risk Committee and should require a code change
(and associated review) to modify, not a configuration edit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class KRIDirection(str, Enum):  # noqa: UP042
    HIGHER_IS_WORSE = "higher_is_worse"  # e.g., OOA count — higher values are worse
    LOWER_IS_WORSE = "lower_is_worse"    # e.g., competition rate — lower values are worse


class KRIStatus(str, Enum):  # noqa: UP042
    GREEN = "Green"
    YELLOW = "Yellow"
    RED = "Red"


@dataclass(frozen=True)
class KRIThreshold:
    kri_id: str
    metric_name: str
    direction: KRIDirection
    green_threshold: float   # value at/below (higher_is_worse) or at/above (lower_is_worse) which status is Green
    yellow_threshold: float  # Green/Yellow boundary
    red_threshold: float     # Yellow/Red boundary
    unit: str                # e.g., "count", "rate (0–1)", "days"
    rationale: str           # Why these thresholds, what they reflect operationally


def evaluate_kri(threshold: KRIThreshold, value: float) -> KRIStatus:
    """Evaluate a KRI value against its threshold and return a status.

    For HIGHER_IS_WORSE: value <= green_threshold → Green; value <= yellow_threshold → Yellow; else Red.
    For LOWER_IS_WORSE:  value >= green_threshold → Green; value >= yellow_threshold → Yellow; else Red.
    """
    if threshold.direction == KRIDirection.HIGHER_IS_WORSE:
        if value <= threshold.green_threshold:
            status = KRIStatus.GREEN
        elif value <= threshold.yellow_threshold:
            status = KRIStatus.YELLOW
        else:
            status = KRIStatus.RED
    else:  # LOWER_IS_WORSE
        if value >= threshold.green_threshold:
            status = KRIStatus.GREEN
        elif value >= threshold.yellow_threshold:
            status = KRIStatus.YELLOW
        else:
            status = KRIStatus.RED

    logger.debug("KRI %s: value=%.3f → %s", threshold.kri_id, value, status.value)
    return status


def load_kri_catalog() -> list[KRIThreshold]:
    """Return the canonical KRI catalog as approved by the Risk Committee.

    Thresholds are hardcoded here by design — see module docstring.
    """
    return [
        KRIThreshold(
            kri_id="KRI-001",
            metric_name="OOA Risk Count",
            direction=KRIDirection.HIGHER_IS_WORSE,
            green_threshold=5,
            yellow_threshold=15,
            red_threshold=15,
            unit="count",
            rationale=(
                "An enterprise with more than 15 risks operating outside appetite simultaneously "
                "indicates systemic control failure or threshold miscalibration. Green (≤5) reflects "
                "a well-controlled portfolio with isolated exceptions; Yellow (6–15) indicates emerging "
                "concentration requiring prioritized remediation; Red (>15) triggers mandatory ERM "
                "committee escalation."
            ),
        ),
        KRIThreshold(
            kri_id="KRI-002",
            metric_name="OOA Persistence Rate",
            direction=KRIDirection.HIGHER_IS_WORSE,
            green_threshold=0.20,
            yellow_threshold=0.40,
            red_threshold=0.40,
            unit="rate (0–1)",
            rationale=(
                "OOA risks persisting beyond 60 days indicate either inadequate remediation velocity "
                "or incorrectly set appetite thresholds. A persistence rate above 40% suggests structural "
                "control gaps that cannot be addressed through routine action plan management alone."
            ),
        ),
        KRIThreshold(
            kri_id="KRI-003",
            metric_name="Action Plan Overdue Rate (High-Priority)",
            direction=KRIDirection.HIGHER_IS_WORSE,
            green_threshold=0.10,
            yellow_threshold=0.25,
            red_threshold=0.25,
            unit="rate (0–1)",
            rationale=(
                "High-priority action plans are attached to the most severe OOA risks. An overdue rate "
                "above 25% means more than 1 in 4 critical remediations are past their committed completion "
                "date, which directly increases regulatory examination exposure and loss event probability."
            ),
        ),
        KRIThreshold(
            kri_id="KRI-004",
            metric_name="Average Days Overdue (High-Priority Actions)",
            direction=KRIDirection.HIGHER_IS_WORSE,
            green_threshold=15.0,
            yellow_threshold=30.0,
            red_threshold=30.0,
            unit="days",
            rationale=(
                "Average aging of overdue high-priority actions reflects remediation execution discipline. "
                "Thresholds are set below standard regulatory examination cycle windows: more than 30 days "
                "average overdue represents a pattern that will be visible in routine examinations and "
                "difficult to explain without documented remediation plans."
            ),
        ),
        KRIThreshold(
            kri_id="KRI-005",
            metric_name="Assessment Staleness Rate",
            direction=KRIDirection.HIGHER_IS_WORSE,
            green_threshold=0.10,
            yellow_threshold=0.25,
            red_threshold=0.25,
            unit="rate (0–1)",
            rationale=(
                "Risk scores lose validity after 90 days absent a reassessment. A staleness rate above "
                "25% means the risk inventory no longer reflects current conditions and KRI metrics "
                "computed from stale scores are unreliable. Regulators specifically examine whether risk "
                "assessments reflect current business activities."
            ),
        ),
        KRIThreshold(
            kri_id="KRI-006",
            metric_name="Critical RADS Count",
            direction=KRIDirection.HIGHER_IS_WORSE,
            green_threshold=0.0,
            yellow_threshold=3.0,
            red_threshold=3.0,
            unit="count",
            rationale=(
                "Critical RADS risks (score >0.75) represent breaches where residual risk exceeds "
                "three-quarters of the theoretical maximum severity space above appetite. Any single "
                "Critical RADS risk warrants immediate executive notification; more than three indicates "
                "a portfolio-level crisis requiring board-level reporting."
            ),
        ),
    ]


def kri_status_summary(kri_values: dict[str, float]) -> dict[str, KRIStatus]:
    """Evaluate a set of KRI values against the catalog and return a status dict.

    Args:
        kri_values: Mapping of {kri_id: observed_value}.

    Returns:
        Mapping of {kri_id: KRIStatus} for each provided kri_id.
    """
    catalog = {t.kri_id: t for t in load_kri_catalog()}
    results: dict[str, KRIStatus] = {}

    for kri_id, value in kri_values.items():
        threshold = catalog.get(kri_id)
        if threshold is None:
            logger.warning("KRI %s not found in catalog — skipping.", kri_id)
            continue
        results[kri_id] = evaluate_kri(threshold, value)

    red_count = sum(1 for s in results.values() if s == KRIStatus.RED)
    yellow_count = sum(1 for s in results.values() if s == KRIStatus.YELLOW)
    green_count = sum(1 for s in results.values() if s == KRIStatus.GREEN)

    logger.info(
        "KRI Dashboard — Red: %d | Yellow: %d | Green: %d",
        red_count,
        yellow_count,
        green_count,
    )

    return results
