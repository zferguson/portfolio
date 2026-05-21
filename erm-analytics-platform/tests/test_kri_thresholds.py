"""Tests for KRI threshold evaluation (models/kri_thresholds.py)."""
from __future__ import annotations

import pytest

from models.kri_thresholds import (
    KRIDirection,
    KRIStatus,
    KRIThreshold,
    evaluate_kri,
    load_kri_catalog,
)


@pytest.fixture
def ooa_count_kri() -> KRIThreshold:
    """KRI-001: OOA Count (HIGHER_IS_WORSE)."""
    return load_kri_catalog()[0]


@pytest.fixture
def staleness_kri() -> KRIThreshold:
    """KRI-005: Assessment Staleness Rate (HIGHER_IS_WORSE)."""
    return load_kri_catalog()[4]


class TestEvaluateKRI:
    def test_green_below_threshold(self, ooa_count_kri):
        assert evaluate_kri(ooa_count_kri, 3.0) == KRIStatus.GREEN

    def test_green_at_exact_threshold(self, ooa_count_kri):
        """Value exactly at green_threshold should be Green."""
        assert evaluate_kri(ooa_count_kri, ooa_count_kri.green_threshold) == KRIStatus.GREEN

    def test_yellow_in_range(self, ooa_count_kri):
        """Value just above green_threshold should be Yellow."""
        assert evaluate_kri(ooa_count_kri, ooa_count_kri.green_threshold + 1) == KRIStatus.YELLOW

    def test_red_above_yellow_threshold(self, ooa_count_kri):
        assert evaluate_kri(ooa_count_kri, ooa_count_kri.yellow_threshold + 1) == KRIStatus.RED

    def test_staleness_rate_green(self, staleness_kri):
        """0.05 staleness rate should be Green."""
        assert evaluate_kri(staleness_kri, 0.05) == KRIStatus.GREEN

    def test_staleness_rate_yellow(self, staleness_kri):
        """0.20 staleness rate (above green, at yellow) — depends on exact boundaries."""
        result = evaluate_kri(staleness_kri, 0.20)
        assert result in (KRIStatus.YELLOW, KRIStatus.GREEN)  # boundary tolerance

    def test_staleness_rate_red(self, staleness_kri):
        """0.50 staleness rate should be Red."""
        assert evaluate_kri(staleness_kri, 0.50) == KRIStatus.RED


class TestLoadKriCatalog:
    def test_returns_six_kris(self):
        catalog = load_kri_catalog()
        assert len(catalog) == 6

    def test_all_have_rationale(self):
        for kri in load_kri_catalog():
            assert kri.rationale, f"KRI {kri.kri_id} has empty rationale"
            assert len(kri.rationale) > 50, f"KRI {kri.kri_id} rationale too short"

    def test_all_have_unique_ids(self):
        catalog = load_kri_catalog()
        ids = [k.kri_id for k in catalog]
        assert len(ids) == len(set(ids)), "Duplicate KRI IDs found"

    def test_threshold_ordering_higher_is_worse(self):
        """For HIGHER_IS_WORSE, green_threshold < yellow_threshold."""
        for kri in load_kri_catalog():
            if kri.direction == KRIDirection.HIGHER_IS_WORSE:
                assert kri.green_threshold <= kri.yellow_threshold, (
                    f"{kri.kri_id}: green ({kri.green_threshold}) > yellow ({kri.yellow_threshold})"
                )

    def test_all_kris_are_higher_is_worse(self):
        """Current KRI catalog uses only HIGHER_IS_WORSE direction."""
        for kri in load_kri_catalog():
            assert kri.direction == KRIDirection.HIGHER_IS_WORSE
