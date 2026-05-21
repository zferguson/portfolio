"""Data quality check framework for ERM pipeline records.

Implements a protocol-based DQ check system where each check is a class with
a run(df) method that returns a DQResult. The run_dq_suite() function executes
all checks and aggregates results into a DQReport with markdown output capability.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

import pandas as pd

logger = logging.getLogger(__name__)


@runtime_checkable
class DQCheck(Protocol):
    """Protocol for data quality checks."""
    check_name: str

    def run(self, df: pd.DataFrame) -> DQResult:
        ...


@dataclass
class DQResult:
    """Result of a single data quality check."""
    check_name: str
    passed: bool
    n_violations: int
    violation_examples: pd.DataFrame
    message: str


@dataclass
class DQReport:
    """Aggregated data quality report for a single DataFrame."""
    table_name: str
    results: list[DQResult] = field(default_factory=list)
    run_at: datetime = field(default_factory=datetime.now)

    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def to_markdown(self) -> str:
        lines = [
            f"# Data Quality Report: {self.table_name}",
            "",
            f"**Run at:** {self.run_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Overall Status:** {'✅ PASSED' if self.passed() else '❌ FAILED'}",
            "",
            "| Check | Status | Violations | Message |",
            "|-------|--------|------------|---------|",
        ]
        for r in self.results:
            status = "✅ Pass" if r.passed else "❌ Fail"
            lines.append(f"| {r.check_name} | {status} | {r.n_violations} | {r.message} |")
        return "\n".join(lines)


@dataclass
class NullCheck:
    """Flag rows with null values in specified columns."""
    columns: list[str]
    check_name: str = field(init=False)

    def __post_init__(self) -> None:
        self.check_name = f"NullCheck({', '.join(self.columns)})"

    def run(self, df: pd.DataFrame) -> DQResult:
        present_cols = [c for c in self.columns if c in df.columns]
        if not present_cols:
            return DQResult(self.check_name, True, 0, pd.DataFrame(), "All specified columns absent — skipped")
        null_mask = df[present_cols].isnull().any(axis=1)
        n = int(null_mask.sum())
        return DQResult(
            check_name=self.check_name,
            passed=n == 0,
            n_violations=n,
            violation_examples=df[null_mask].head(5),
            message=f"{n} rows with nulls in {present_cols}" if n > 0 else "No nulls found",
        )


@dataclass
class RangeCheck:
    """Flag rows where a column value falls outside [min_val, max_val]."""
    column: str
    min_val: float
    max_val: float
    check_name: str = field(init=False)

    def __post_init__(self) -> None:
        self.check_name = f"RangeCheck({self.column}: [{self.min_val}, {self.max_val}])"

    def run(self, df: pd.DataFrame) -> DQResult:
        if self.column not in df.columns:
            return DQResult(self.check_name, True, 0, pd.DataFrame(), f"Column {self.column!r} absent — skipped")
        out_of_range = ~df[self.column].between(self.min_val, self.max_val, inclusive="both")
        n = int(out_of_range.sum())
        return DQResult(
            check_name=self.check_name,
            passed=n == 0,
            n_violations=n,
            violation_examples=df[out_of_range].head(5),
            message=f"{n} values outside [{self.min_val}, {self.max_val}]" if n > 0 else "All values in range",
        )


@dataclass
class ReferentialIntegrityCheck:
    """Flag rows where a foreign key column references a value not in valid_values."""
    column: str
    valid_values: set
    check_name: str = field(init=False)

    def __post_init__(self) -> None:
        self.check_name = f"ReferentialIntegrityCheck({self.column})"

    def run(self, df: pd.DataFrame) -> DQResult:
        if self.column not in df.columns:
            return DQResult(self.check_name, True, 0, pd.DataFrame(), f"Column {self.column!r} absent — skipped")
        orphan_mask = ~df[self.column].isin(self.valid_values)
        n = int(orphan_mask.sum())
        return DQResult(
            check_name=self.check_name,
            passed=n == 0,
            n_violations=n,
            violation_examples=df[orphan_mask].head(5),
            message=f"{n} orphaned FK values in {self.column!r}" if n > 0 else "All FKs valid",
        )


@dataclass
class DuplicateCheck:
    """Flag rows with duplicate values in the specified key columns."""
    columns: list[str]
    check_name: str = field(init=False)

    def __post_init__(self) -> None:
        self.check_name = f"DuplicateCheck({', '.join(self.columns)})"

    def run(self, df: pd.DataFrame) -> DQResult:
        present_cols = [c for c in self.columns if c in df.columns]
        if not present_cols:
            return DQResult(self.check_name, True, 0, pd.DataFrame(), "All key columns absent — skipped")
        dup_mask = df.duplicated(subset=present_cols, keep=False)
        n = int(dup_mask.sum())
        return DQResult(
            check_name=self.check_name,
            passed=n == 0,
            n_violations=n,
            violation_examples=df[dup_mask].head(5),
            message=f"{n} duplicate rows on {present_cols}" if n > 0 else "No duplicates found",
        )


@dataclass
class DateLogicCheck:
    """Flag rows where earlier_col > later_col (date ordering violation)."""
    earlier_col: str
    later_col: str
    check_name: str = field(init=False)

    def __post_init__(self) -> None:
        self.check_name = f"DateLogicCheck({self.earlier_col} <= {self.later_col})"

    def run(self, df: pd.DataFrame) -> DQResult:
        if self.earlier_col not in df.columns or self.later_col not in df.columns:
            missing = [c for c in [self.earlier_col, self.later_col] if c not in df.columns]
            return DQResult(self.check_name, True, 0, pd.DataFrame(), f"Columns absent: {missing} — skipped")
        both_present = df[self.earlier_col].notna() & df[self.later_col].notna()
        violation_mask = both_present & (df[self.earlier_col] > df[self.later_col])
        n = int(violation_mask.sum())
        return DQResult(
            check_name=self.check_name,
            passed=n == 0,
            n_violations=n,
            violation_examples=df[violation_mask].head(5),
            message=f"{n} rows where {self.earlier_col} > {self.later_col}" if n > 0 else "Date ordering valid",
        )


def run_dq_suite(df: pd.DataFrame, checks: list[DQCheck], table_name: str = "unknown") -> DQReport:
    """Execute a list of DQ checks against a DataFrame.

    Args:
        df: DataFrame to validate.
        checks: List of DQCheck instances to run.
        table_name: Label for the report.

    Returns:
        DQReport with pass/fail results per check.
    """
    report = DQReport(table_name=table_name)
    for check in checks:
        result = check.run(df)
        report.results.append(result)
        if result.passed:
            logger.debug("DQ %s: PASS", result.check_name)
        else:
            logger.warning("DQ %s: FAIL — %s", result.check_name, result.message)
    status = "PASSED" if report.passed() else "FAILED"
    logger.info("DQ suite for '%s': %s (%d checks)", table_name, status, len(checks))
    return report
