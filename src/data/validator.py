"""
src.data.validator
==================
Schema and quality validation for raw and processed DataFrames.

This module defines reusable :class:`DataValidator` that checks:

- Required column presence.
- Null rates against configurable thresholds.
- Numeric range constraints.
- Uniqueness constraints.

Results are returned as structured :class:`ValidationReport` dataclasses so
that downstream pipeline stages can decide whether to halt or continue with
warnings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ColumnCheck:
    """A single column-level validation rule."""

    column: str
    rule: str
    passed: bool
    detail: str = ""


@dataclass
class ValidationReport:
    """
    Aggregated result of all validation checks on a DataFrame.

    Attributes
    ----------
    passed:
        ``True`` if all checks passed (or only warnings were raised).
    checks:
        List of individual :class:`ColumnCheck` results.
    errors:
        Checks that caused a hard failure.
    warnings:
        Checks that raised soft warnings.
    """

    passed: bool = True
    checks: list[ColumnCheck] = field(default_factory=list)
    errors: list[ColumnCheck] = field(default_factory=list)
    warnings: list[ColumnCheck] = field(default_factory=list)

    def add(self, check: ColumnCheck, *, is_warning: bool = False) -> None:
        self.checks.append(check)
        if not check.passed:
            if is_warning:
                self.warnings.append(check)
                logger.warning(
                    "Validation WARNING [{col}] {rule}: {detail}",
                    col=check.column,
                    rule=check.rule,
                    detail=check.detail,
                )
            else:
                self.errors.append(check)
                self.passed = False
                logger.error(
                    "Validation FAILED [{col}] {rule}: {detail}",
                    col=check.column,
                    rule=check.rule,
                    detail=check.detail,
                )

    def summary(self) -> str:
        total = len(self.checks)
        failed = len(self.errors)
        warned = len(self.warnings)
        return (
            f"Validation {'PASSED' if self.passed else 'FAILED'}: "
            f"{total} checks, {failed} errors, {warned} warnings."
        )


class DataValidator:
    """
    Validates a Pandas DataFrame against a set of configurable rules.

    Usage
    -----
        validator = DataValidator(
            required_columns=["customer_id", "amount"],
            max_null_rate={"amount": 0.0, "category_id": 0.1},
        )
        report = validator.validate(df)
        if not report.passed:
            raise ValueError(report.summary())
    """

    def __init__(
        self,
        required_columns: list[str] | None = None,
        max_null_rate: dict[str, float] | None = None,
        unique_columns: list[str] | None = None,
        numeric_ranges: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.required_columns: list[str] = required_columns or []
        self.max_null_rate: dict[str, float] = max_null_rate or {}
        self.unique_columns: list[str] = unique_columns or []
        self.numeric_ranges: dict[str, tuple[float, float]] = numeric_ranges or {}

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """
        Run all configured validation checks against ``df``.

        Parameters
        ----------
        df:
            The DataFrame to validate.

        Returns
        -------
        ValidationReport
            Structured report with per-check results.
        """
        report = ValidationReport()

        self._check_required_columns(df, report)
        self._check_null_rates(df, report)
        self._check_unique_columns(df, report)
        self._check_numeric_ranges(df, report)

        logger.info(report.summary())
        return report

    # ── Private check methods ─────────────────────────────────────────────────

    def _check_required_columns(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col in self.required_columns:
            present = col in df.columns
            report.add(
                ColumnCheck(
                    column=col,
                    rule="required_present",
                    passed=present,
                    detail="" if present else f"Column '{col}' is missing from DataFrame.",
                )
            )

    def _check_null_rates(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col, max_rate in self.max_null_rate.items():
            if col not in df.columns:
                continue
            null_rate = df[col].isna().mean()
            passed = null_rate <= max_rate
            report.add(
                ColumnCheck(
                    column=col,
                    rule="null_rate",
                    passed=passed,
                    detail=(
                        f"null_rate={null_rate:.4f} exceeds threshold={max_rate:.4f}"
                        if not passed
                        else ""
                    ),
                ),
                is_warning=(max_rate > 0),
            )

    def _check_unique_columns(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col in self.unique_columns:
            if col not in df.columns:
                continue
            n_dupes = df[col].duplicated().sum()
            passed = n_dupes == 0
            report.add(
                ColumnCheck(
                    column=col,
                    rule="unique",
                    passed=passed,
                    detail=f"{n_dupes} duplicate values found." if not passed else "",
                )
            )

    def _check_numeric_ranges(
        self, df: pd.DataFrame, report: ValidationReport
    ) -> None:
        for col, (lo, hi) in self.numeric_ranges.items():
            if col not in df.columns:
                continue
            out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
            passed = out_of_range == 0
            report.add(
                ColumnCheck(
                    column=col,
                    rule="numeric_range",
                    passed=passed,
                    detail=(
                        f"{out_of_range} values outside [{lo}, {hi}]"
                        if not passed
                        else ""
                    ),
                ),
                is_warning=True,
            )
