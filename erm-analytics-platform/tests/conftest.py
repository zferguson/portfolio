"""Pytest fixtures for the ERM analytics test suite.

All DataFrame fixtures are session-scoped: the 150-risk synthetic dataset is
generated once per test session and shared across all tests. This keeps the
suite fast while ensuring deterministic, reproducible data (seed=42).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Add project root to path so imports work without installing the package
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.synthetic.generate_action_plans import generate_action_plans
from data.synthetic.generate_assessments import generate_assessments
from data.synthetic.generate_risks import generate_risks
from models.rads import add_rads_columns
from pipeline.transform.derive import add_derived_action_fields, add_derived_risk_fields


@pytest.fixture(scope="session")
def risks_df() -> pd.DataFrame:
    """Full 150-row synthetic risks dataset, with derived fields added."""
    raw = generate_risks(seed=42, output_dir=None)
    return add_derived_risk_fields(raw)


@pytest.fixture(scope="session")
def assessments_df(risks_df: pd.DataFrame) -> pd.DataFrame:
    """300-450 synthetic assessment records, derived from risks_df."""
    return generate_assessments(risks_df=risks_df, seed=42, output_dir=None)


@pytest.fixture(scope="session")
def action_plans_df(risks_df: pd.DataFrame) -> pd.DataFrame:
    """180-220 synthetic action plan records, with derived fields added."""
    raw = generate_action_plans(risks_df=risks_df, seed=42, output_dir=None)
    return add_derived_action_fields(raw)


@pytest.fixture(scope="session")
def enriched_risks_df(risks_df: pd.DataFrame) -> pd.DataFrame:
    """Risks with RADS columns added."""
    return add_rads_columns(risks_df)


@pytest.fixture(scope="session")
def ooa_risks_df(risks_df: pd.DataFrame) -> pd.DataFrame:
    """Subset of risks_df where ooa_flag is True."""
    return risks_df[risks_df["ooa_flag"] == True].copy().reset_index(drop=True)


@pytest.fixture
def sample_risk_row() -> dict:
    """A single risk dict for unit testing calculate_rads."""
    return {
        "risk_id": "test-001",
        "risk_name": "Test Risk",
        "risk_category": "Cybersecurity",
        "residual_score": 15,
        "appetite_threshold": 12,
    }
