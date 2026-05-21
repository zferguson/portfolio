"""Tests for the RADS model (models/rads.py)."""
from __future__ import annotations

import pytest

from models.rads import (
    add_rads_columns,
    calculate_rads,
    get_rads_tier,
    portfolio_rads_summary,
)


class TestCalculateRads:
    def test_within_appetite_zero_deviation(self):
        """Residual exactly at threshold → RADS = 0.0."""
        assert calculate_rads(10, 10) == 0.0

    def test_within_appetite_below_threshold(self):
        """Residual below threshold → RADS = 0.0."""
        assert calculate_rads(8, 10) == 0.0

    def test_positive_deviation(self):
        """Residual above threshold → RADS > 0."""
        rads = calculate_rads(14, 10)
        assert rads > 0.0
        assert rads == pytest.approx(4 / 15, rel=1e-6)

    def test_max_breach(self):
        """residual_score = 25, appetite_threshold = 10 → RADS = 1.0."""
        rads = calculate_rads(25, 10)
        assert rads == pytest.approx(1.0, rel=1e-6)

    def test_min_threshold_max_score(self):
        """residual_score = 25, threshold = 1 → RADS = 1.0 (24/24)."""
        rads = calculate_rads(25, 1)
        assert rads == pytest.approx(1.0, rel=1e-6)

    def test_never_exceeds_one(self):
        """RADS is always clamped to [0, 1]."""
        assert calculate_rads(25, 1) <= 1.0
        assert calculate_rads(25, 25) <= 1.0

    def test_never_negative(self):
        """RADS is never negative."""
        assert calculate_rads(1, 25) >= 0.0
        assert calculate_rads(0, 10) >= 0.0


class TestGetRadsTier:
    @pytest.mark.parametrize("rads,expected_tier", [
        (0.0, "Within Appetite"),
        (-0.1, "Within Appetite"),   # negative = within appetite
        (0.001, "Minor Breach"),
        (0.25, "Minor Breach"),      # upper boundary belongs to Minor
        (0.251, "Moderate Breach"),
        (0.50, "Moderate Breach"),   # upper boundary belongs to Moderate
        (0.501, "Significant Breach"),
        (0.75, "Significant Breach"),
        (0.751, "Critical Breach"),
        (1.0, "Critical Breach"),
    ])
    def test_tier_boundaries(self, rads: float, expected_tier: str):
        assert get_rads_tier(rads) == expected_tier


class TestAddRadsColumns:
    def test_columns_added(self, risks_df):
        enriched = add_rads_columns(risks_df)
        assert "rads_score" in enriched.columns
        assert "rads_tier" in enriched.columns

    def test_no_nulls(self, risks_df):
        enriched = add_rads_columns(risks_df)
        assert enriched["rads_score"].notna().all()
        assert enriched["rads_tier"].notna().all()

    def test_within_appetite_rads_zero(self, risks_df):
        """All within-appetite risks must have RADS = 0.0."""
        enriched = add_rads_columns(risks_df)
        within = enriched[~enriched["ooa_flag"]]
        assert (within["rads_score"] == 0.0).all()

    def test_ooa_risks_positive_rads(self, risks_df):
        """All OOA risks must have RADS > 0."""
        enriched = add_rads_columns(risks_df)
        ooa = enriched[enriched["ooa_flag"]]
        if not ooa.empty:
            assert (ooa["rads_score"] > 0.0).all()

    def test_original_df_unchanged(self, risks_df):
        """add_rads_columns must not mutate the input DataFrame."""
        original_cols = set(risks_df.columns)
        _ = add_rads_columns(risks_df)
        assert set(risks_df.columns) == original_cols


class TestPortfolioRadsSummary:
    def test_returns_rads_summary(self, enriched_risks_df):
        summary = portfolio_rads_summary(enriched_risks_df)
        assert summary.total_risks == len(enriched_risks_df)

    def test_tier_distribution_sums_to_total(self, enriched_risks_df):
        summary = portfolio_rads_summary(enriched_risks_df)
        assert sum(summary.tier_distribution.values()) == summary.total_risks

    def test_expected_tiers_present(self, enriched_risks_df):
        summary = portfolio_rads_summary(enriched_risks_df)
        expected_tiers = {"Within Appetite", "Minor Breach", "Moderate Breach",
                          "Significant Breach", "Critical Breach"}
        assert expected_tiers == set(summary.tier_distribution.keys())

    def test_weighted_avg_rads_in_range(self, enriched_risks_df):
        summary = portfolio_rads_summary(enriched_risks_df)
        assert 0.0 <= summary.weighted_avg_rads <= 1.0
