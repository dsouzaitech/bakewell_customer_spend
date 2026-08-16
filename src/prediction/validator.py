"""
src.prediction.validator
=========================
Input validation for production inference -- Phase 8.

``ValidationResult``
    Carries pass/fail status, a list of error messages, and a list of
    warnings (non-fatal issues).

``InputValidator``
    Validates a :class:`~src.prediction.preprocessor.PreprocessedFeatures`
    object before it is passed to the model:

    * Feature count matches the model expectation.
    * No NaN or Inf values remain after preprocessing.
    * No zero-variance (all-constant) feature columns.
    * Customer ID list is non-empty.
    * Numeric dtype check.

Usage::

    validator = InputValidator(expected_feature_count=18)
    result = validator.validate(preprocessed)
    if not result.is_valid:
        raise ValueError(result.error_summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Outcome of a validation pass."""

    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.is_valid = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def error_summary(self) -> str:
        return "; ".join(self.errors)

    def __str__(self) -> str:
        status = "PASS" if self.is_valid else "FAIL"
        parts = [f"[{status}]"]
        if self.errors:
            parts.append(f"Errors: {self.errors}")
        if self.warnings:
            parts.append(f"Warnings: {self.warnings}")
        return " | ".join(parts)


class InputValidator:
    """
    Validates preprocessed features before scoring.

    Parameters
    ----------
    expected_feature_count:
        Number of features the model was trained on.
        ``0`` skips the count check.
    expected_feature_names:
        Ordered feature names.  When provided, validates column names too.
    allow_zero_variance:
        If False, emits a warning for constant features.  Default True.
    """

    def __init__(
        self,
        expected_feature_count: int = 0,
        expected_feature_names: list[str] | None = None,
        allow_zero_variance: bool = True,
    ) -> None:
        self.expected_feature_count = expected_feature_count
        self.expected_feature_names = expected_feature_names or []
        self.allow_zero_variance = allow_zero_variance

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def validate(self, features: Any) -> ValidationResult:
        """
        Validate a :class:`~src.prediction.preprocessor.PreprocessedFeatures`.

        Parameters
        ----------
        features:
            Preprocessed feature container.

        Returns
        -------
        ValidationResult
        """
        result = ValidationResult()

        # 1. Non-empty
        if not features.customer_ids:
            result.add_error("No customers to score (customer_ids is empty).")
            return result

        X = features.X
        if X.empty:
            result.add_error("Feature matrix X is empty.")
            return result

        # 2. Feature count
        if self.expected_feature_count > 0 and X.shape[1] != self.expected_feature_count:
            result.add_error(
                f"Feature count mismatch: got {X.shape[1]}, "
                f"expected {self.expected_feature_count}."
            )

        # 3. Column names
        if self.expected_feature_names:
            actual = list(X.columns)
            if actual != self.expected_feature_names:
                missing  = set(self.expected_feature_names) - set(actual)
                extra    = set(actual) - set(self.expected_feature_names)
                if missing:
                    result.add_error(f"Missing feature columns: {sorted(missing)}")
                if extra:
                    result.add_warning(f"Unexpected extra columns (will be dropped): {sorted(extra)}")

        # 4. NaN check
        arr = X.values
        nan_count = int(np.isnan(arr).sum())
        if nan_count > 0:
            result.add_error(
                f"{nan_count} NaN value(s) remain in feature matrix "
                "after preprocessing."
            )

        # 5. Inf check
        inf_count = int(np.isinf(arr).sum())
        if inf_count > 0:
            result.add_error(
                f"{inf_count} Inf value(s) remain in feature matrix."
            )

        # 6. Numeric dtype
        non_numeric = [c for c in X.columns if not np.issubdtype(X[c].dtype, np.number)]
        if non_numeric:
            result.add_error(
                f"Non-numeric columns in feature matrix: {non_numeric}"
            )

        # 7. Zero-variance warning
        if not self.allow_zero_variance:
            zero_var = [c for c in X.columns if X[c].nunique() <= 1]
            if zero_var:
                result.add_warning(f"Zero-variance columns: {zero_var}")

        if result.is_valid:
            logger.debug(
                "[Validator] PASS: {n} customers x {f} features.",
                n=len(features.customer_ids), f=X.shape[1],
            )
        else:
            logger.warning("[Validator] FAIL: {e}", e=result.error_summary())

        return result


# Allow Any typing for the validate() signature
from typing import Any  # noqa: E402
