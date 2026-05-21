"""Tests for derived field computation (pipeline/transform/derive.py)."""
from __future__ import annotations

import pandas as pd

from models.rads import APPETITE_THRESHOLDS
from pipeline.transform.derive import add_derived_risk_fields


class TestAddDerivedRiskFields:
    def test_inherent_score_equals_likelihood_times_impact(self, risks_df):
        """inherent_score must always equal inherent_likelihood × inherent_impact."""
        expected = risks_df["inherent_likelihood"] * risks_df["inherent_impact"]
        pd.testing.assert_series_equal(
            risks_df["inherent_score"], expected, check_names=False
        )

    def test_residual_score_equals_likelihood_times_impact(self, risks_df):
        expected = risks_df["residual_likelihood"] * risks_df["residual_impact"]
        pd.testing.assert_series_equal(
            risks_df["residual_score"], expected, check_names=False
        )

    def test_inherent_score_in_valid_range(self, risks_df):
        assert risks_df["inherent_score"].between(1, 25).all()

    def test_residual_score_in_valid_range(self, risks_df):
        assert risks_df["residual_score"].between(1, 25).all()

    def test_ooa_flag_matches_appetite_threshold(self, risks_df):
        """ooa_flag must be True iff residual_score > category appetite threshold."""
        for _, row in risks_df.iterrows():
            threshold = APPETITE_THRESHOLDS.get(row["risk_category"], 10)
            expected = row["residual_score"] > threshold
            assert row["ooa_flag"] == expected, (
                f"risk_id={row['risk_id']}: residual={row['residual_score']}, "
                f"threshold={threshold}, ooa_flag={row['ooa_flag']}"
            )

    def test_ooa_boundary_at_threshold(self):
        """residual_score == threshold → NOT OOA (strictly greater than)."""
        df = pd.DataFrame([{
            "risk_id": "T01", "risk_name": "Test", "risk_category": "Cybersecurity",
            "inherent_likelihood": 3, "inherent_impact": 4,
            "residual_likelihood": 3, "residual_impact": 4,
            "last_assessed_date": pd.Timestamp("2024-01-01"),
        }])
        # Cybersecurity threshold = 12; residual_score = 3*4 = 12 → should NOT be OOA
        result = add_derived_risk_fields(df)
        assert result.loc[0, "ooa_flag"] == False

    def test_ooa_above_threshold(self):
        """residual_score == threshold + 1 → IS OOA."""
        df = pd.DataFrame([{
            "risk_id": "T02", "risk_name": "Test", "risk_category": "Cybersecurity",
            "inherent_likelihood": 3, "inherent_impact": 5,
            "residual_likelihood": 3, "residual_impact": 5,  # 3*5=15 > 12
            "last_assessed_date": pd.Timestamp("2024-01-01"),
        }])
        result = add_derived_risk_fields(df)
        assert result.loc[0, "ooa_flag"] == True

    def test_staleness_flag_above_90_days(self):
        """Risks assessed >90 days ago must be flagged stale."""
        old_date = pd.Timestamp.today() - pd.Timedelta(days=100)
        recent_date = pd.Timestamp.today() - pd.Timedelta(days=30)
        df = pd.DataFrame([
            {"risk_id": "R1", "risk_name": "A", "risk_category": "Operational",
             "inherent_likelihood": 2, "inherent_impact": 3,
             "residual_likelihood": 2, "residual_impact": 3,
             "last_assessed_date": old_date},
            {"risk_id": "R2", "risk_name": "B", "risk_category": "Operational",
             "inherent_likelihood": 2, "inherent_impact": 3,
             "residual_likelihood": 2, "residual_impact": 3,
             "last_assessed_date": recent_date},
        ])
        result = add_derived_risk_fields(df)
        assert result.loc[0, "staleness_flag"] == True
        assert result.loc[1, "staleness_flag"] == False

    def test_days_since_assessed_non_negative(self, risks_df):
        """days_since_assessed must be non-negative for all records."""
        assert (risks_df["days_since_assessed"] >= 0).all()


class TestAddDerivedActionFields:
    def test_days_overdue_never_negative(self, action_plans_df):
        """days_overdue must be >= 0 for all records."""
        assert (action_plans_df["days_overdue"] >= 0).all()

    def test_overdue_flag_false_for_completed(self, action_plans_df):
        """Completed action plans must not be flagged overdue."""
        completed = action_plans_df[action_plans_df["status"] == "Completed"]
        if not completed.empty:
            assert (completed["action_plan_overdue_flag"] == False).all()

    def test_overdue_flag_false_for_future_due(self, action_plans_df):
        """Action plans with future due dates must not be flagged overdue."""
        today = pd.Timestamp.today().normalize()
        future = action_plans_df[action_plans_df["due_date"] > today]
        if not future.empty:
            assert (future["action_plan_overdue_flag"] == False).all()
