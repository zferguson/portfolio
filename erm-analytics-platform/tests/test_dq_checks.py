"""Tests for data quality checks (quality/dq_checks.py)."""
from __future__ import annotations

import pandas as pd

from quality.dq_checks import (
    DateLogicCheck,
    DQReport,
    DuplicateCheck,
    NullCheck,
    RangeCheck,
    ReferentialIntegrityCheck,
    run_dq_suite,
)


class TestNullCheck:
    def test_passes_on_clean_data(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = NullCheck(columns=["a", "b"]).run(df)
        assert result.passed
        assert result.n_violations == 0

    def test_fails_on_null_value(self):
        df = pd.DataFrame({"a": [1, None, 3]})
        result = NullCheck(columns=["a"]).run(df)
        assert not result.passed
        assert result.n_violations == 1

    def test_missing_column_skipped(self):
        df = pd.DataFrame({"a": [1, 2]})
        result = NullCheck(columns=["nonexistent"]).run(df)
        assert result.passed  # absent column is skipped, not failed


class TestRangeCheck:
    def test_passes_within_range(self):
        df = pd.DataFrame({"score": [1, 3, 5]})
        result = RangeCheck(column="score", min_val=1, max_val=5).run(df)
        assert result.passed

    def test_fails_above_max(self):
        df = pd.DataFrame({"score": [1, 3, 6]})
        result = RangeCheck(column="score", min_val=1, max_val=5).run(df)
        assert not result.passed
        assert result.n_violations == 1

    def test_fails_below_min(self):
        df = pd.DataFrame({"score": [0, 3, 5]})
        result = RangeCheck(column="score", min_val=1, max_val=5).run(df)
        assert not result.passed

    def test_boundary_values_pass(self):
        """Values exactly at min and max must pass."""
        df = pd.DataFrame({"score": [1, 5]})
        result = RangeCheck(column="score", min_val=1, max_val=5).run(df)
        assert result.passed


class TestReferentialIntegrityCheck:
    def test_passes_when_all_fks_valid(self):
        df = pd.DataFrame({"risk_id": ["a", "b", "c"]})
        result = ReferentialIntegrityCheck(column="risk_id", valid_values={"a", "b", "c", "d"}).run(df)
        assert result.passed

    def test_fails_on_orphaned_fk(self):
        df = pd.DataFrame({"risk_id": ["a", "b", "ORPHAN"]})
        result = ReferentialIntegrityCheck(column="risk_id", valid_values={"a", "b"}).run(df)
        assert not result.passed
        assert result.n_violations == 1


class TestDuplicateCheck:
    def test_passes_on_unique_data(self):
        df = pd.DataFrame({"id": ["a", "b", "c"]})
        result = DuplicateCheck(columns=["id"]).run(df)
        assert result.passed

    def test_fails_on_duplicate(self):
        df = pd.DataFrame({"id": ["a", "b", "a"]})
        result = DuplicateCheck(columns=["id"]).run(df)
        assert not result.passed
        assert result.n_violations == 2  # both instances of 'a' are flagged


class TestDateLogicCheck:
    def test_passes_when_order_valid(self):
        df = pd.DataFrame({
            "created_date": pd.to_datetime(["2023-01-01", "2023-06-01"]),
            "last_assessed_date": pd.to_datetime(["2024-01-01", "2024-06-01"]),
        })
        result = DateLogicCheck(earlier_col="created_date", later_col="last_assessed_date").run(df)
        assert result.passed

    def test_fails_when_order_violated(self):
        df = pd.DataFrame({
            "created_date": pd.to_datetime(["2025-01-01"]),
            "last_assessed_date": pd.to_datetime(["2023-01-01"]),
        })
        result = DateLogicCheck(earlier_col="created_date", later_col="last_assessed_date").run(df)
        assert not result.passed
        assert result.n_violations == 1

    def test_ignores_null_dates(self):
        """Rows with null dates in either column should not trigger violations."""
        df = pd.DataFrame({
            "created_date": pd.to_datetime([None, "2023-01-01"]),
            "last_assessed_date": pd.to_datetime(["2024-01-01", None]),
        })
        result = DateLogicCheck(earlier_col="created_date", later_col="last_assessed_date").run(df)
        assert result.passed


class TestDQReport:
    def test_to_markdown_contains_table_header(self):
        report = DQReport(table_name="test_table")
        report.results.append(
            NullCheck(columns=["a"]).run(pd.DataFrame({"a": [1, 2]}))
        )
        md = report.to_markdown()
        assert "| Check |" in md
        assert "test_table" in md

    def test_passed_true_when_all_checks_pass(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        checks = [NullCheck(columns=["a"]), RangeCheck(column="a", min_val=1, max_val=5)]
        report = run_dq_suite(df, checks, table_name="test")
        assert report.passed()

    def test_passed_false_when_any_check_fails(self):
        df = pd.DataFrame({"a": [1, None]})
        report = run_dq_suite(df, [NullCheck(columns=["a"])], table_name="test")
        assert not report.passed()
