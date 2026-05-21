"""Completeness report for ERM record types."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

logger = logging.getLogger(__name__)

COMPLETENESS_WARN_THRESHOLD = 0.95  # fields below this rate flagged as WARNING
COMPLETENESS_FAIL_THRESHOLD = 0.80  # fields below this rate flagged as FAIL


def generate_completeness_report(df: pd.DataFrame, record_type: str) -> pd.DataFrame:
    """Compute column completeness statistics for a DataFrame.

    Args:
        df: DataFrame to analyze.
        record_type: Label for the record type (e.g., "risks", "assessments").

    Returns:
        DataFrame with columns: record_type, column, total_rows, null_count,
        null_pct, complete_pct, status.
    """
    total = len(df)
    rows = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        complete_pct = 1.0 - (null_count / total) if total > 0 else 1.0
        if complete_pct < COMPLETENESS_FAIL_THRESHOLD:
            status = "FAIL"
        elif complete_pct < COMPLETENESS_WARN_THRESHOLD:
            status = "WARNING"
        else:
            status = "OK"
        rows.append({
            "record_type": record_type,
            "column": col,
            "total_rows": total,
            "null_count": null_count,
            "null_pct": round((null_count / total) if total > 0 else 0.0, 4),
            "complete_pct": round(complete_pct, 4),
            "status": status,
        })
    result = pd.DataFrame(rows)
    n_warn = (result["status"] == "WARNING").sum()
    n_fail = (result["status"] == "FAIL").sum()
    logger.info(
        "Completeness report for '%s': %d columns, %d WARNING, %d FAIL",
        record_type, len(result), n_warn, n_fail,
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=os.environ.get("LOG_LEVEL", "INFO"),
    )
    from pipeline.extract.grc_client import GRCClient
    from pipeline.transform.clean import clean_action_plans, clean_assessments, clean_risks

    output_dir = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
    output_dir.mkdir(parents=True, exist_ok=True)

    client = GRCClient()
    risks = clean_risks(client.get_risks())
    assessments = clean_assessments(client.get_assessments(), set(risks["risk_id"]))
    action_plans = clean_action_plans(client.get_action_plans(), set(risks["risk_id"]))

    all_reports = pd.concat([
        generate_completeness_report(risks, "risks"),
        generate_completeness_report(assessments, "assessments"),
        generate_completeness_report(action_plans, "action_plans"),
    ])

    report_path = output_dir / "completeness_report.md"
    lines = ["# Completeness Report", "", all_reports.to_markdown(index=False)]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Written to %s", report_path)
