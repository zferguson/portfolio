"""Synthetic action plan generator. 1-3 per OOA risk, plus some for non-OOA risks."""
import logging
import sys
import uuid
from datetime import timedelta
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

# Action plan title prefixes and suffixes — realistic remediation language
_ACTION_PREFIXES: list[str] = [
    "Implement enhanced monitoring controls for",
    "Develop and execute tabletop exercise for",
    "Conduct gap assessment of",
    "Remediate identified control deficiency in",
    "Design and implement compensating controls for",
    "Establish formal escalation procedures for",
    "Perform root cause analysis and remediation of",
    "Develop comprehensive policy and procedure update for",
    "Engage third-party review to validate controls for",
    "Implement automated alerting and reporting for",
    "Document and test recovery procedures for",
    "Strengthen supervisory framework for",
]

_ACTION_SUFFIXES: dict[str, list[str]] = {
    "Operational": [
        "trade settlement reconciliation process",
        "key-person dependency in critical operations",
        "business continuity plan execution",
        "client onboarding workflow controls",
        "segregation of duties framework",
        "corporate action processing controls",
        "change management procedures",
        "operational capacity planning",
    ],
    "Technology": [
        "legacy system migration risk",
        "patch management program",
        "application access control framework",
        "data pipeline reliability controls",
        "disaster recovery testing program",
        "shadow IT governance",
        "API security controls",
        "software development lifecycle standards",
    ],
    "Regulatory/Compliance": [
        "Regulation Best Interest compliance program",
        "AML transaction monitoring workflow",
        "books and records retention practices",
        "supervisory procedures for remote workforce",
        "advertising and communications review process",
        "MNPI controls and information barriers",
        "annual compliance review findings",
        "outside business activity disclosure program",
    ],
    "Financial": [
        "concentration risk monitoring framework",
        "counterparty credit exposure controls",
        "liquidity stress testing program",
        "fee calculation and billing audit process",
        "capital adequacy assessment procedures",
        "margin exposure monitoring controls",
        "financial reporting accuracy controls",
        "revenue concentration risk mitigation",
    ],
    "Strategic": [
        "fee compression scenario planning",
        "technology competitive gap analysis",
        "talent retention and succession program",
        "strategic partnership concentration risk",
        "ESG disclosure framework",
        "client attrition early warning program",
        "product innovation roadmap controls",
        "distribution channel diversification plan",
    ],
    "Third-Party": [
        "vendor due diligence and oversight program",
        "cloud provider concentration risk controls",
        "sub-advisor monitoring framework",
        "outsourced function oversight procedures",
        "third-party administrator reconciliation process",
        "vendor financial stability monitoring",
        "technology vendor lifecycle management",
        "cloud exit strategy documentation",
    ],
    "Conduct": [
        "conflicts of interest disclosure program",
        "personal account dealing surveillance",
        "sales practice suitability review process",
        "gifts and entertainment monitoring controls",
        "whistleblower program and reporting culture",
        "senior investor protection procedures",
        "churning and excessive trading surveillance",
        "insider trading prevention controls",
    ],
    "Cybersecurity": [
        "phishing simulation and awareness program",
        "privileged access management controls",
        "ransomware response and recovery procedures",
        "endpoint security coverage gaps",
        "cloud security configuration standards",
        "incident detection and response maturity",
        "third-party cybersecurity assessment program",
        "identity and access management for privileged systems",
    ],
}

_DEFAULT_SUFFIXES: list[str] = [
    "identified risk exposure",
    "control environment gaps",
    "remediation action items",
    "risk management framework",
]


def _build_action_title(rng: np.random.Generator, category: str) -> str:
    """Construct a realistic action plan title for the given risk category."""
    prefix = str(rng.choice(_ACTION_PREFIXES))
    suffixes = _ACTION_SUFFIXES.get(category, _DEFAULT_SUFFIXES)
    suffix = str(rng.choice(suffixes))
    return f"{prefix} {suffix}"


def _priority(residual_score: int) -> str:
    """Derive action plan priority from residual score."""
    if residual_score >= 12:
        return "High"
    if residual_score >= 8:
        return "Medium"
    return "Low"


def generate_action_plans(
    risks_df: pd.DataFrame | None = None,
    seed: int = 42,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Generate 180-220 synthetic action plan records.

    All OOA risks receive 1-3 action plans. Non-OOA risks have a ~30% chance
    of receiving one action plan each. Due dates, statuses, and completion dates
    reflect a realistic mix of open, in-progress, overdue, and completed items.

    Args:
        risks_df: Risks DataFrame. If None, loaded from data/synthetic/risks.parquet.
        seed: Random seed for reproducibility.
        output_dir: If provided, write action_plans.parquet to this directory.

    Returns:
        DataFrame with one row per action plan record.
    """
    if risks_df is None:
        parquet_path = Path(__file__).resolve().parent / "risks.parquet"
        risks_df = pd.read_parquet(parquet_path)
        logger.info("Loaded %d risks from %s", len(risks_df), parquet_path)

    rng = np.random.default_rng(seed)
    today = pd.Timestamp.today().normalize()

    rows: list[dict] = []

    ooa_risks = risks_df[risks_df["ooa_flag"] == True]  # noqa: E712
    non_ooa_risks = risks_df[risks_df["ooa_flag"] == False]  # noqa: E712

    # All OOA risks get 1-3 action plans
    for _, risk in ooa_risks.iterrows():
        n_plans = int(rng.integers(1, 4))  # 1, 2, or 3
        for _ in range(n_plans):
            rows.append(_build_row(risk, rng, today))

    # Non-OOA risks: ~30% get 1 action plan each.
    # With a typical portfolio of ~130+ non-OOA risks this drives the bulk of
    # the 180-220 total target; all non-OOA risks are included to meet that range.
    for _, risk in non_ooa_risks.iterrows():
        # Every non-OOA risk gets exactly 1 plan; ~25% get a second plan
        rows.append(_build_row(risk, rng, today))
        if rng.random() < 0.25:
            rows.append(_build_row(risk, rng, today))

    df = pd.DataFrame(rows)
    df = df.sort_values(["risk_id", "created_date"]).reset_index(drop=True)

    logger.info(
        "Generated %d action plan records for %d OOA risks and %d non-OOA risks.",
        len(df),
        len(ooa_risks),
        len(non_ooa_risks),
    )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "action_plans.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Wrote action plans to %s", out_path)

    return df


def _build_row(risk: pd.Series, rng: np.random.Generator, today: pd.Timestamp) -> dict:
    """Build a single action plan row for the given risk."""
    dept = str(risk["department"])
    category = str(risk["risk_category"])
    residual_score = int(risk["residual_score"])

    owner_pool = OWNERS.get(dept, ["Unknown"])
    owner = str(rng.choice(owner_pool))

    title = _build_action_title(rng, category)
    priority = _priority(residual_score)

    # created_date: 30-180 days ago
    days_ago_created = int(rng.integers(30, 181))
    created_date = today - pd.Timedelta(days=days_ago_created)

    # due_date mix: 60% future, 25% past-overdue, 15% within past 30 days
    due_roll = rng.random()
    if due_roll < 0.60:
        # Future: 30-180 days from today
        days_forward = int(rng.integers(30, 181))
        due_date = today + pd.Timedelta(days=days_forward)
    elif due_roll < 0.85:
        # Past-overdue: 1-180 days in the past
        days_past = int(rng.integers(1, 181))
        due_date = today - pd.Timedelta(days=days_past)
    else:
        # Recently completed window: within past 30 days
        days_recent = int(rng.integers(1, 31))
        due_date = today - pd.Timedelta(days=days_recent)

    # Status logic
    completed_date = None
    if due_date < today:
        # Past due date
        if rng.random() < 0.70:
            status = "Overdue"
        else:
            status = "Completed"
            completion_offset = int(rng.integers(0, 14))
            completed_date = due_date + timedelta(days=completion_offset)
    else:
        # Future due date
        status = str(rng.choice(["Open", "In Progress"], p=[0.4, 0.6]))

    # days_overdue: only meaningful when status is Overdue
    if status == "Overdue":
        days_overdue = max(0, (today - due_date).days)
    else:
        days_overdue = 0

    return {
        "action_plan_id": str(uuid.uuid4()),
        "risk_id": str(risk["risk_id"]),
        "title": title,
        "owner": owner,
        "department": dept,
        "priority": priority,
        "created_date": created_date,
        "due_date": due_date,
        "status": status,
        "completed_date": completed_date,
        "days_overdue": days_overdue,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    risks = pd.read_parquet(
        Path(__file__).resolve().parent / "risks.parquet"
    )
    generate_action_plans(
        risks_df=risks,
        output_dir=Path(__file__).resolve().parent,
    )
