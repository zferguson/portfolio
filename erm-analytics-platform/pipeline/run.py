"""Pipeline orchestrator — runs the full ERM analytics pipeline.

Execution sequence:
    1. Extract: retrieve risks, assessments, action plans via GRCClient
    2. Clean: standardize fields, validate FK integrity
    3. Derive: compute all derived fields from raw components
    4. Crosswalk: join risks to FINRA examination priority taxonomy
    5. Calibration: audit scoring calibration; warn if metrics unreliable
    6. Models: apply RADS scoring
    7. Load: write outputs to Parquet and optionally publish to Tableau
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.rads import add_rads_columns, portfolio_rads_summary
from models.scoring_calibration import run_calibration_audit
from pipeline.extract.grc_client import GRCClient
from pipeline.load.parquet_writer import write_parquet
from pipeline.load.tableau_publisher import TableauPublisher
from pipeline.transform.clean import clean_action_plans, clean_assessments, clean_risks
from pipeline.transform.crosswalk import apply_finra_crosswalk
from pipeline.transform.derive import add_derived_action_fields, add_derived_risk_fields
from quality.dq_checks import DuplicateCheck, NullCheck, RangeCheck, run_dq_suite

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=os.environ.get("LOG_LEVEL", "INFO"),
)
logger = logging.getLogger(__name__)

TAXONOMY_PATH = PROJECT_ROOT / "data" / "regulatory" / "crosswalk" / "finra_theme_taxonomy.csv"


def run_pipeline(mode: str = "mock", dq_only: bool = False) -> dict[str, pd.DataFrame]:
    """Execute the full ERM analytics pipeline.

    Args:
        mode: "mock" or "live" — passed to GRCClient.
        dq_only: If True, run DQ checks and calibration audit only (no model/load steps).

    Returns:
        Dict of output DataFrames keyed by record type.
    """
    logger.info("Pipeline starting | mode=%s", mode)

    # --- Extract ---
    client = GRCClient(mode=mode)
    risks_raw = client.get_risks()
    assessments_raw = client.get_assessments()
    actions_raw = client.get_action_plans()

    # --- Clean ---
    risks = clean_risks(risks_raw)
    valid_risk_ids = set(risks["risk_id"].tolist())
    assessments = clean_assessments(assessments_raw, valid_risk_ids=valid_risk_ids)
    action_plans = clean_action_plans(actions_raw, valid_risk_ids=valid_risk_ids)

    # --- DQ Checks ---
    risk_checks = [
        NullCheck(columns=["risk_id", "risk_name", "risk_category", "department"]),
        RangeCheck(column="inherent_likelihood", min_val=1, max_val=5),
        RangeCheck(column="inherent_impact", min_val=1, max_val=5),
        RangeCheck(column="residual_likelihood", min_val=1, max_val=5),
        RangeCheck(column="residual_impact", min_val=1, max_val=5),
        DuplicateCheck(columns=["risk_id"]),
    ]
    dq_report = run_dq_suite(risks, risk_checks)
    if not dq_report.passed():
        logger.warning("DQ checks failed — review dq_report before trusting metrics")

    if dq_only:
        logger.info("dq_only=True — skipping model and load steps")
        return {"risks": risks, "assessments": assessments, "action_plans": action_plans}

    # --- Derive ---
    risks = add_derived_risk_fields(risks)
    action_plans = add_derived_action_fields(action_plans)

    # --- Calibration Audit ---
    calibration = run_calibration_audit(risks)
    if not calibration.passed:
        logger.warning(
            "Calibration failed — RADS scores and ratio metrics flagged as unreliable. "
            "Proceeding with pipeline but downstream consumers should treat these with caution."
        )

    # --- FINRA Crosswalk ---
    if TAXONOMY_PATH.exists():
        risks = apply_finra_crosswalk(risks, TAXONOMY_PATH)
    else:
        logger.warning("FINRA taxonomy not found at %s — skipping crosswalk", TAXONOMY_PATH)

    # --- RADS Model ---
    risks = add_rads_columns(risks)
    summary = portfolio_rads_summary(risks)
    logger.info("Portfolio RADS:\n%s", summary)

    # --- Load ---
    output_dir = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
    write_parquet(risks, "risks_enriched", output_dir=output_dir)
    write_parquet(assessments, "assessments_clean", output_dir=output_dir)
    write_parquet(action_plans, "action_plans_enriched", output_dir=output_dir)

    publisher = TableauPublisher()
    publisher.publish_datasource(risks, "ERM Risk Inventory")

    logger.info("Pipeline complete")
    return {"risks": risks, "assessments": assessments, "action_plans": action_plans}


def main() -> None:
    parser = argparse.ArgumentParser(description="ERM Analytics Pipeline")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock",
                        help="Data source mode (default: mock)")
    parser.add_argument("--dq-only", action="store_true",
                        help="Run DQ checks and calibration audit only")
    args = parser.parse_args()
    run_pipeline(mode=args.mode, dq_only=args.dq_only)


if __name__ == "__main__":
    main()
