"""
tests/test_data.py
==================
Unit tests for data loading, validation, and feature engineering.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.validator import DataValidator
from src.features.engineering import FeatureEngineer


# ──────────────────────────────────────────────────────────────────────────────
# DataValidator
# ──────────────────────────────────────────────────────────────────────────────


class TestDataValidator:

    def test_passes_with_all_required_columns_present(self) -> None:
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        validator = DataValidator(required_columns=["a", "b"])
        report = validator.validate(df)
        assert report.passed

    def test_fails_when_required_column_missing(self) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        validator = DataValidator(required_columns=["a", "missing_col"])
        report = validator.validate(df)
        assert not report.passed
        assert any(c.column == "missing_col" for c in report.errors)

    def test_passes_null_rate_check_within_threshold(self) -> None:
        df = pd.DataFrame({"amount": [1.0, 2.0, None, 4.0]})
        validator = DataValidator(max_null_rate={"amount": 0.30})
        report = validator.validate(df)
        # 25% nulls ≤ 30% threshold — should produce no errors (may warn)
        assert len(report.errors) == 0

    def test_fails_null_rate_check_when_threshold_zero(self) -> None:
        df = pd.DataFrame({"amount": [1.0, None]})
        validator = DataValidator(max_null_rate={"amount": 0.0})
        report = validator.validate(df)
        assert not report.passed

    def test_unique_column_check_fails_on_duplicates(self) -> None:
        df = pd.DataFrame({"id": [1, 1, 2]})
        validator = DataValidator(unique_columns=["id"])
        report = validator.validate(df)
        assert not report.passed

    def test_unique_column_check_passes_on_no_duplicates(self) -> None:
        df = pd.DataFrame({"id": [1, 2, 3]})
        validator = DataValidator(unique_columns=["id"])
        report = validator.validate(df)
        assert report.passed

    def test_numeric_range_check_produces_warning_on_violation(self) -> None:
        df = pd.DataFrame({"amount": [10, -5, 200]})
        validator = DataValidator(numeric_ranges={"amount": (0.0, 100.0)})
        report = validator.validate(df)
        # Numeric range violations are soft warnings, not errors.
        assert len(report.warnings) > 0

    def test_summary_string_contains_status(self) -> None:
        df = pd.DataFrame({"x": [1, 2]})
        validator = DataValidator(required_columns=["x"])
        report = validator.validate(df)
        summary = report.summary()
        assert "PASSED" in summary or "FAILED" in summary


# ──────────────────────────────────────────────────────────────────────────────
# FeatureEngineer
# ──────────────────────────────────────────────────────────────────────────────


class TestFeatureEngineer:

    def test_rfm_features_added(self, sample_transaction_df: pd.DataFrame) -> None:
        fe = FeatureEngineer()
        result = fe.build_rfm_features(sample_transaction_df)
        expected_cols = [
            "recency_days", "recency_log",
            "frequency", "frequency_log",
            "monetary", "monetary_log",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_spend_ratios_added(self, sample_transaction_df: pd.DataFrame) -> None:
        fe = FeatureEngineer()
        df_rfm = fe.build_rfm_features(sample_transaction_df)
        result = fe.build_spend_ratios(df_rfm)
        assert "aov_vs_median_ratio" in result.columns
        assert "spend_percentile" in result.columns

    def test_run_all_returns_more_columns(self, sample_transaction_df: pd.DataFrame) -> None:
        fe = FeatureEngineer()
        result = fe.run_all(sample_transaction_df)
        assert len(result.columns) > len(sample_transaction_df.columns)

    def test_rfm_does_not_mutate_input(self, sample_transaction_df: pd.DataFrame) -> None:
        original_cols = list(sample_transaction_df.columns)
        fe = FeatureEngineer()
        fe.build_rfm_features(sample_transaction_df)
        assert list(sample_transaction_df.columns) == original_cols

    def test_monetary_log_is_non_negative(self, sample_transaction_df: pd.DataFrame) -> None:
        fe = FeatureEngineer()
        result = fe.build_rfm_features(sample_transaction_df)
        assert (result["monetary_log"] >= 0).all()

    def test_spend_percentile_between_zero_and_one(
        self, sample_transaction_df: pd.DataFrame
    ) -> None:
        fe = FeatureEngineer()
        result = fe.run_all(sample_transaction_df)
        assert result["spend_percentile"].between(0, 1).all()
