"""Synthetic risk record generator for the ERM analytics platform."""
import logging
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from models.rads import APPETITE_THRESHOLDS

logger = logging.getLogger(__name__)

RISK_CATEGORIES = list(APPETITE_THRESHOLDS.keys())

DEPARTMENTS = [
    "Compliance", "Technology", "Operations", "Finance", "Legal",
    "HR", "Investment Management", "Wealth Management", "Internal Audit", "Enterprise Risk",
]

# 3-4 owners per department — realistic full names
OWNERS = {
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

# Realistic risk names per category — mix of specific and general
RISK_NAMES = {
    "Operational": [
        "Manual reconciliation error in trade settlement process",
        "Key-person dependency in critical operations function",
        "Inadequate business continuity plan for core trading systems",
        "Operational process failure in client onboarding workflow",
        "Insufficient documentation of critical operational procedures",
        "Processing errors in corporate action events",
        "Breakdown in segregation of duties for cash management",
        "Vendor operational failure impacting service delivery",
        "Inadequate change management controls for operational systems",
        "Data entry errors in client account maintenance",
        "Failure to execute client instructions in a timely manner",
        "Inadequate capacity planning for peak volume periods",
    ],
    "Technology": [
        "Legacy system architecture creating scalability constraints",
        "Inadequate patch management for critical infrastructure",
        "Application access controls insufficiently granular",
        "Technology debt accumulation in core trading platform",
        "Data pipeline reliability risk for regulatory reporting",
        "Cloud migration risk and data residency compliance",
        "Insufficient API security controls for third-party integrations",
        "Disaster recovery gaps in secondary data center",
        "Unmanaged shadow IT proliferation across business units",
        "Inadequate software development lifecycle controls",
        "System availability risk for client-facing platforms",
        "Data governance gaps in analytical systems",
    ],
    "Regulatory/Compliance": [
        "Regulation Best Interest compliance gap in advisory recommendations",
        "Form CRS disclosure inadequacy for dual-registrant obligations",
        "AML transaction monitoring alert disposition backlogs",
        "FINRA Rule 4511 books and records retention deficiency",
        "Supervisory procedures inadequate for remote supervision model",
        "Regulation SHO compliance gaps in short sale marking",
        "Outside business activity disclosure and approval process",
        "Customer complaint handling and escalation deficiencies",
        "Annual compliance review program inadequacy",
        "Advertising and communications review process gaps",
        "Material non-public information (MNPI) controls weakness",
        "Options supervision inadequate for complex strategies",
    ],
    "Financial": [
        "Concentration risk in fixed income portfolio liquidity",
        "Counterparty credit exposure in prime brokerage relationships",
        "Interest rate sensitivity in fee-based revenue model",
        "Insufficient liquidity buffer for stress scenario redemptions",
        "Revenue concentration in top-tier client relationships",
        "Inaccurate cost basis reporting creating tax liability exposure",
        "Capital adequacy risk under adverse market conditions",
        "Margin call risk concentration in volatile market conditions",
        "Fee calculation errors in advisory billing processes",
        "Financial reporting accuracy in complex product structures",
    ],
    "Strategic": [
        "Failure to adapt business model to evolving fee compression",
        "Competitor technology investment creating market share risk",
        "Talent acquisition risk in quantitative and technology roles",
        "Strategic partnership dependency creating single-source risk",
        "Regulatory change risk impacting core business model",
        "Merger and acquisition integration execution risk",
        "Client attrition risk from advisor departure",
        "Product innovation gap relative to competitive landscape",
        "Reputation risk from ESG performance disclosure inadequacy",
        "Distribution channel concentration creating revenue volatility",
    ],
    "Third-Party": [
        "Critical vendor due diligence and oversight program gaps",
        "Cloud service provider concentration and exit strategy",
        "Custodian bank operational risk and financial stability",
        "Data vendor accuracy and timeliness for investment decisions",
        "Sub-advisor oversight and monitoring program deficiency",
        "Outsourced compliance function oversight inadequacy",
        "Technology vendor support lifecycle and obsolescence risk",
        "Third-party administrator data accuracy and reconciliation",
        "Broker-dealer counterparty credit and settlement risk",
        "Legal and regulatory change at key outsourced providers",
    ],
    "Conduct": [
        "Conflicts of interest disclosure and management program gaps",
        "Employee personal trading and front-running prevention",
        "Sales practice suitability in complex product recommendations",
        "Gifts and entertainment policy compliance and monitoring",
        "Whistleblower retaliation risk and reporting culture",
        "Senior investor protection and undue influence prevention",
        "Churning and excessive trading in discretionary accounts",
        "Supervision of registered representative outside activities",
        "Insider trading risk in research-adjacent roles",
        "Cultural tone at the top and ethical decision-making",
    ],
    "Cybersecurity": [
        "Phishing and social engineering attack surface",
        "Privileged access management and credential hygiene",
        "Ransomware and destructive malware risk to critical systems",
        "Third-party cybersecurity risk in vendor integrations",
        "Data exfiltration risk from insider threat",
        "Endpoint security gaps across distributed workforce",
        "Cloud security configuration management and drift",
        "Incident detection and response capability maturity",
        "Client data breach and notification obligation risk",
        "Distributed denial of service risk to client platforms",
        "Software supply chain security and dependency risk",
        "Identity and access management for privileged systems",
    ],
}

# Natural department alignment per risk category
_NATURAL_DEPT: dict[str, str] = {
    "Operational": "Operations",
    "Technology": "Technology",
    "Regulatory/Compliance": "Compliance",
    "Financial": "Finance",
    "Strategic": "Enterprise Risk",
    "Third-Party": "Enterprise Risk",
    "Conduct": "Compliance",
    "Cybersecurity": "Technology",
}


def _dept_weights(category: str) -> list[float]:
    """Return sampling weights over DEPARTMENTS, biased toward the natural match."""
    natural = _NATURAL_DEPT.get(category)
    weights = [1.0] * len(DEPARTMENTS)
    if natural and natural in DEPARTMENTS:
        idx = DEPARTMENTS.index(natural)
        weights[idx] = 5.0
    total = sum(weights)
    return [w / total for w in weights]


def generate_risks(seed: int = 42, output_dir: Path | None = None) -> pd.DataFrame:
    """Generate 150 synthetic risk records.

    Args:
        seed: Random seed for reproducibility.
        output_dir: If provided, write risks.parquet to this directory.

    Returns:
        DataFrame with one row per risk record.
    """
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.today().normalize()

    # --- Assign risk names, cycling through each category's list ---
    rows: list[dict] = []
    # Distribute 150 risks across 8 categories: ~18-19 each
    category_counts = {cat: 18 for cat in RISK_CATEGORIES}
    # Add 2 extras to reach 150 (8*18 = 144, need 6 more)
    extras = rng.choice(RISK_CATEGORIES, size=6, replace=False)
    for cat in extras:
        category_counts[cat] += 1

    for category, count in category_counts.items():
        names_pool = RISK_NAMES[category]
        dept_weights = _dept_weights(category)
        threshold = APPETITE_THRESHOLDS[category]

        for i in range(count):
            risk_name = names_pool[i % len(names_pool)]

            dept = rng.choice(DEPARTMENTS, p=dept_weights)
            owner = rng.choice(OWNERS[dept])

            inherent_likelihood = int(rng.integers(1, 6))
            inherent_impact = int(rng.integers(1, 6))
            residual_likelihood = int(np.minimum(inherent_likelihood, rng.integers(1, 6)))
            residual_impact = int(np.minimum(inherent_impact, rng.integers(1, 6)))

            inherent_score = inherent_likelihood * inherent_impact
            residual_score = residual_likelihood * residual_impact
            ooa_flag = residual_score > threshold

            # created_date: 1-3 years before today
            days_ago_created = int(rng.integers(365, 365 * 3 + 1))
            created_date = today - pd.Timedelta(days=days_ago_created)

            # last_assessed_date: 30-365 days before today
            # ~25% forced to be >90 days ago
            if rng.random() < 0.25:
                days_ago_assessed = int(rng.integers(91, 366))
            else:
                days_ago_assessed = int(rng.integers(30, 91))
            last_assessed_date = today - pd.Timedelta(days=days_ago_assessed)

            status = "Under Review" if rng.random() < 0.10 else "Active"

            rows.append({
                "risk_id": str(uuid.uuid4()),
                "risk_name": risk_name,
                "risk_category": category,
                "department": dept,
                "owner": owner,
                "inherent_likelihood": inherent_likelihood,
                "inherent_impact": inherent_impact,
                "inherent_score": inherent_score,
                "residual_likelihood": residual_likelihood,
                "residual_impact": residual_impact,
                "residual_score": residual_score,
                "ooa_flag": ooa_flag,
                "created_date": created_date,
                "last_assessed_date": last_assessed_date,
                "status": status,
            })

    df = pd.DataFrame(rows)

    # --- Calibration injection 1: Technology department score compression ---
    # Force 70% of Technology-owned risks to have inherent_impact = 4
    tech_mask = df["department"] == "Technology"
    tech_indices = df.index[tech_mask].tolist()
    n_compress = int(0.70 * len(tech_indices))
    compress_idx = rng.choice(tech_indices, size=n_compress, replace=False)
    df.loc[compress_idx, "inherent_impact"] = 4
    df.loc[compress_idx, "inherent_score"] = df.loc[compress_idx, "inherent_likelihood"] * 4

    # --- Calibration injection 2: Regulatory/Compliance risks in Compliance dept ---
    # Inflate inherent_likelihood by 1 (clipped to 5)
    reg_compliance_mask = (
        (df["risk_category"] == "Regulatory/Compliance") & (df["department"] == "Compliance")
    )
    df.loc[reg_compliance_mask, "inherent_likelihood"] = np.minimum(
        5, df.loc[reg_compliance_mask, "inherent_likelihood"] + 1
    )
    df.loc[reg_compliance_mask, "inherent_score"] = (
        df.loc[reg_compliance_mask, "inherent_likelihood"] * df.loc[reg_compliance_mask, "inherent_impact"]
    )

    # Recalculate residual fields after injection to ensure residual <= inherent
    df["residual_likelihood"] = np.minimum(df["residual_likelihood"], df["inherent_likelihood"]).astype(int)
    df["residual_impact"] = np.minimum(df["residual_impact"], df["inherent_impact"]).astype(int)
    df["residual_score"] = df["residual_likelihood"] * df["residual_impact"]

    # Recalculate ooa_flag after all score adjustments
    df["ooa_flag"] = df.apply(
        lambda r: r["residual_score"] > APPETITE_THRESHOLDS[r["risk_category"]], axis=1
    )

    logger.info("Generated %d risk records.", len(df))

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "risks.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Wrote risks to %s", out_path)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    generate_risks(output_dir=Path("data/synthetic"))
