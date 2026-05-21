"""Synthetic assessment record generator. 2-3 assessments per risk, showing scoring history."""
import logging
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from models.rads import APPETITE_THRESHOLDS  # noqa: F401 — kept for parity with sibling modules

logger = logging.getLogger(__name__)

# 3-4 owners per department — mirrors generate_risks.py
OWNERS: dict[str, list[str]] = {
    "Compliance": ["Sarah Chen", "Marcus Williams", "Priya Patel", "James Thornton"],
    "Technology": ["David Park", "Rachel Torres", "Kevin O'Brien", "Ananya Sharma"],
    "Operations": ["Michael Foster", "Lisa Nakamura", "Robert Chang"],
    "Finance": ["Jennifer Walsh", "Carlos Ruiz", "Amanda Peterson", "Thomas Lee"],
    "Legal": ["Christopher Davis", "Sophia Martinez"],
    "HR": ["Patricia Kim", "Brandon Scott", "Michelle Rivera"],
    "Investment Management": ["Andrew Chen", "Catherine Brooks", "William Okafor", "Diana Flores"],
    "Wealth Management": ["Nathan Pierce", "Olivia Grant", "Samuel Johnson"],
    "Internal Audit": ["Rebecca Yang", "Daniel Murphy", "Nicole Thompson"],
    "Enterprise Risk": ["Jonathan Reid", "Stephanie Wu", "Marcus Johnson", "Claire Dupont"],
}

_ASSESSMENT_NOTES: dict[str, list[str]] = {
    "Operational": [
        "Score unchanged following quarterly review.",
        "Residual controls strengthened — score reduced.",
        "Process walkthrough identified additional exposure; inherent score elevated.",
        "Control testing confirmed design effectiveness; no score change.",
        "New procedure implemented; reassessment scheduled for next quarter.",
        "Escalated to senior management following operational incident.",
        "Staffing changes increased key-person dependency; score revised upward.",
        "Automation initiative partially complete; residual score lowered.",
    ],
    "Technology": [
        "Score unchanged following quarterly review.",
        "Patch cycle remediation completed; residual score reduced.",
        "Legacy migration delayed; inherent score elevated.",
        "Penetration test findings incorporated into residual assessment.",
        "Control design gaps identified in access review; score revised.",
        "Disaster recovery test passed; residual impact score reduced.",
        "Architecture review identified new exposure vector; score updated.",
        "Cloud migration progress validated; no score change at this time.",
    ],
    "Regulatory/Compliance": [
        "Score unchanged following quarterly review.",
        "Inherent score elevated due to recent regulatory changes.",
        "Examination findings incorporated; residual likelihood increased.",
        "Remediation plan milestone achieved; residual score reduced.",
        "No regulatory developments since last assessment; score maintained.",
        "Enhanced supervisory procedures adopted; residual score lowered.",
        "Regulatory guidance issued; re-evaluation of inherent impact completed.",
        "Control gap identified during annual compliance review; score revised.",
    ],
    "Financial": [
        "Score unchanged following quarterly review.",
        "Market volatility assessment triggered interim review; score revised.",
        "Liquidity stress test results incorporated; inherent impact elevated.",
        "Concentration limits tightened; residual score reduced.",
        "Revenue diversification initiative in progress; no score change yet.",
        "Counterparty review completed; residual likelihood reduced.",
        "Fee structure review identified new exposure; inherent score updated.",
        "Capital adequacy confirmed above minimum threshold; score maintained.",
    ],
    "Strategic": [
        "Score unchanged following quarterly review.",
        "Competitive landscape shift identified; inherent score elevated.",
        "Strategic initiative progress validated; residual score reduced.",
        "Board discussion on strategic risk; assessment updated to reflect guidance.",
        "Talent retention program launched; residual likelihood reduced.",
        "Market share data reviewed; no score change warranted.",
        "Partnership concentration reassessed following contract renewal.",
        "ESG disclosure framework adopted; residual score adjusted.",
    ],
    "Third-Party": [
        "Score unchanged following quarterly review.",
        "Annual vendor risk assessment completed; score revised.",
        "Sub-advisor monitoring findings elevated residual likelihood.",
        "Contract renewal incorporated enhanced SLA protections; score reduced.",
        "Vendor financial stability review completed; no score change.",
        "Cloud exit strategy documented; residual impact score reduced.",
        "Third-party audit report reviewed; inherent score updated.",
        "On-site due diligence completed; residual score reduced.",
    ],
    "Conduct": [
        "Score unchanged following quarterly review.",
        "Sales practice review findings elevated residual likelihood.",
        "Enhanced training program completed; residual score reduced.",
        "Whistleblower review conducted; no issues identified; score maintained.",
        "Conflicts disclosure update implemented; inherent score revised.",
        "Surveillance review completed; no anomalies; score unchanged.",
        "Regulatory focus area identified; inherent likelihood elevated.",
        "Policy update adopted; residual score adjusted downward.",
    ],
    "Cybersecurity": [
        "Score unchanged following quarterly review.",
        "Penetration test findings elevated inherent score.",
        "Endpoint detection tool deployed; residual score reduced.",
        "Phishing simulation results incorporated; residual likelihood revised.",
        "Incident response tabletop completed; residual impact reduced.",
        "Threat intelligence briefing reflected in inherent assessment.",
        "MFA rollout completed; residual likelihood score lowered.",
        "Third-party security assessment findings updated inherent score.",
    ],
}

_DEFAULT_NOTES = [
    "Score unchanged following quarterly review.",
    "Residual controls strengthened — score reduced.",
    "Inherent score elevated due to new information.",
    "Control gap identified; score revised upward.",
    "Remediation milestone achieved; score reduced.",
]


def _clamp(value: int, lo: int = 1, hi: int = 5) -> int:
    return max(lo, min(hi, value))


def generate_assessments(
    risks_df: pd.DataFrame | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Generate 2-3 assessment records per risk, capturing scoring history.

    Args:
        risks_df: Risks DataFrame. If None, loaded from data/synthetic/risks.parquet.
        seed: Random seed for reproducibility.
        output_dir: If provided, write assessments.parquet to this directory.

    Returns:
        DataFrame with one row per assessment record.
    """
    if risks_df is None:
        parquet_path = Path(__file__).resolve().parent / "risks.parquet"
        risks_df = pd.read_parquet(parquet_path)
        logger.info("Loaded %d risks from %s", len(risks_df), parquet_path)

    rng = np.random.default_rng(seed)


    rows: list[dict] = []

    for _, risk in risks_df.iterrows():
        n_assessments = int(rng.integers(2, 4))  # 2 or 3
        dept = risk["department"]
        category = risk["risk_category"]
        last_assessed = pd.Timestamp(risk["last_assessed_date"]).normalize()

        # Spread assessment dates backward from last_assessed_date over 1-2 years
        span_days = int(rng.integers(365, 731))
        # Generate n_assessments dates, most recent = last_assessed_date
        date_offsets = sorted(
            rng.integers(0, span_days, size=n_assessments - 1).tolist() + [0]
        )
        assessment_dates = [last_assessed - pd.Timedelta(days=int(d)) for d in reversed(date_offsets)]

        notes_pool = _ASSESSMENT_NOTES.get(category, _DEFAULT_NOTES)
        owner_pool = OWNERS.get(dept, ["Unknown"])

        # Base scores from the current risk record
        base_ilik = int(risk["inherent_likelihood"])
        base_iimp = int(risk["inherent_impact"])
        base_rlik = int(risk["residual_likelihood"])
        base_rimp = int(risk["residual_impact"])

        for j, adate in enumerate(assessment_dates):
            is_most_recent = j == len(assessment_dates) - 1

            if is_most_recent:
                # Most recent assessment matches current risk scores exactly
                ilik = base_ilik
                iimp = base_iimp
                rlik = base_rlik
                rimp = base_rimp
            else:
                # Historical: apply ±1 drift to create meaningful scoring history
                drift_ilik = int(rng.integers(-1, 2))
                drift_iimp = int(rng.integers(-1, 2))
                drift_rlik = int(rng.integers(-1, 2))
                drift_rimp = int(rng.integers(-1, 2))

                ilik = _clamp(base_ilik + drift_ilik)
                iimp = _clamp(base_iimp + drift_iimp)
                # Residual must not exceed inherent
                rlik = _clamp(min(base_rlik + drift_rlik, ilik))
                rimp = _clamp(min(base_rimp + drift_rimp, iimp))

            iscore = ilik * iimp
            rscore = rlik * rimp

            note = str(rng.choice(notes_pool))
            assessor = str(rng.choice(owner_pool))

            rows.append({
                "assessment_id": str(uuid.uuid4()),
                "risk_id": risk["risk_id"],
                "assessment_date": adate,
                "assessor": assessor,
                "inherent_likelihood": ilik,
                "inherent_impact": iimp,
                "inherent_score": iscore,
                "residual_likelihood": rlik,
                "residual_impact": rimp,
                "residual_score": rscore,
                "notes": note,
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(["risk_id", "assessment_date"]).reset_index(drop=True)

    logger.info("Generated %d assessment records for %d risks.", len(df), len(risks_df))

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "assessments.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Wrote assessments to %s", out_path)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    risks = pd.read_parquet(
        Path(__file__).resolve().parent / "risks.parquet"
    )
    generate_assessments(
        risks_df=risks,
        output_dir=Path(__file__).resolve().parent,
    )
