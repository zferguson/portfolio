"""Standalone calibration audit runner.

Wraps models.scoring_calibration.run_calibration_audit() and writes
a calibration_report.md artifact to the output directory.

Run standalone:
    python -m quality.calibration_audit
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from models.scoring_calibration import run_calibration_audit

logger = logging.getLogger(__name__)


def run_audit(risks_df: pd.DataFrame, output_dir: Path | None = None) -> str:
    """Run calibration audit and write report to output_dir.

    Args:
        risks_df: Cleaned risks DataFrame.
        output_dir: Directory to write calibration_report.md. Defaults to OUTPUT_DIR env or ./output/.

    Returns:
        Markdown report content as string.
    """
    if output_dir is None:
        output_dir = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output")))
    output_dir.mkdir(parents=True, exist_ok=True)

    report = run_calibration_audit(risks_df)
    markdown = report.to_markdown()

    report_path = output_dir / "calibration_report.md"
    report_path.write_text(markdown, encoding="utf-8")
    logger.info("Calibration report written to %s", report_path)

    return markdown


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=os.environ.get("LOG_LEVEL", "INFO"),
    )
    from pipeline.extract.grc_client import GRCClient
    from pipeline.transform.clean import clean_risks
    from pipeline.transform.derive import add_derived_risk_fields

    client = GRCClient()
    risks_raw = client.get_risks()
    risks = clean_risks(risks_raw)
    risks = add_derived_risk_fields(risks)
    run_audit(risks)
