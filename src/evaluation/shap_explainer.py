"""
src.evaluation.shap_explainer
==============================
SHAP (SHapley Additive exPlanations) integration for Phase 7.

``SHAPExplainer``
    Detects the model type and chooses the most efficient SHAP explainer:

    Tree-based (RF, ExtraTrees, GBM, XGBoost, LightGBM, CatBoost):
        ``shap.TreeExplainer`` -- exact and fast.

    Linear (LinearRegression, Ridge, Lasso, ElasticNet):
        ``shap.LinearExplainer`` -- uses feature covariance.

    Unknown / fallback:
        ``shap.KernelExplainer`` -- model-agnostic, slow.
        Uses a small KMeans summary (``max_samples`` rows) as background.

``compute_shap``
    Module-level convenience function wrapping SHAPExplainer.

Plotting
--------
``plot_shap_summary``  -- beeswarm summary plot (feature impact per sample).
``plot_shap_bar``      -- mean |SHAP| bar chart (global feature importance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SHAPResult:
    """
    Container for SHAP output.

    Attributes
    ----------
    shap_values:    2-D array of shape (n_samples, n_features).
    feature_names:  Ordered list of feature names.
    base_value:     Model expected value (intercept in SHAP terms).
    mean_abs_shap:  Dict mapping feature_name -> mean |SHAP| across samples.
    explainer_type: One of ``"tree"``, ``"linear"``, ``"kernel"``.
    """

    shap_values: np.ndarray
    feature_names: list[str]
    base_value: float
    mean_abs_shap: dict[str, float] = field(default_factory=dict)
    explainer_type: str = "unknown"

    def __post_init__(self) -> None:
        if not self.mean_abs_shap and self.shap_values is not None:
            means = np.abs(self.shap_values).mean(axis=0)
            self.mean_abs_shap = dict(zip(self.feature_names, means.tolist()))


# ---------------------------------------------------------------------------
# Explainer class
# ---------------------------------------------------------------------------


class SHAPExplainer:
    """
    Unified SHAP explainer that adapts to the model type.

    Parameters
    ----------
    model:
        Fitted estimator.
    feature_names:
        Ordered list of feature column names.
    max_samples:
        Maximum background / explain samples.  Caps computation for large sets.
    """

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        max_samples: int = 500,
    ) -> None:
        self.model = model
        self.feature_names = feature_names
        self.max_samples = max_samples
        self._explainer: Any | None = None
        self._explainer_type: str = "unknown"

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def explain(self, X: np.ndarray) -> SHAPResult | None:
        """
        Compute SHAP values for ``X``.

        Parameters
        ----------
        X:
            Feature matrix (n_samples, n_features) as a NumPy array.
            Caller should subsample to ``max_samples`` before passing if needed.

        Returns
        -------
        SHAPResult or None (if SHAP computation fails)
        """
        import shap

        X = np.asarray(X, dtype=float)
        if X.shape[0] > self.max_samples:
            rng = np.random.default_rng(42)
            idx = rng.choice(X.shape[0], self.max_samples, replace=False)
            X = X[idx]

        try:
            explainer, exp_type = self._get_explainer(X)
            raw = explainer(X)

            # shap.Explanation -> values array
            if hasattr(raw, "values"):
                shap_values = raw.values
                base_value = float(np.mean(raw.base_values)) if hasattr(raw, "base_values") else 0.0
            else:
                shap_values = np.array(raw)
                base_value = float(explainer.expected_value) if hasattr(explainer, "expected_value") else 0.0

            # Handle multi-output: take first output
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 0]

            return SHAPResult(
                shap_values=shap_values,
                feature_names=self.feature_names,
                base_value=base_value,
                explainer_type=exp_type,
            )
        except Exception as exc:
            from src.utils.logging import get_logger
            get_logger(__name__).warning(
                "[SHAPExplainer] SHAP computation failed: {e}", e=exc
            )
            return None

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _get_explainer(self, X_background: np.ndarray) -> tuple[Any, str]:
        """Build and cache the appropriate SHAP explainer."""
        if self._explainer is not None:
            return self._explainer, self._explainer_type

        import shap

        model = self.model
        model_type = type(model).__name__.lower()

        # Tree-based models
        _tree_types = {
            "randomforestregressor", "extratreesregressor",
            "gradientboostingregressor", "xgbregressor",
            "lgbmregressor", "catboostregressor",
            "decisiontreeregressor",
        }
        if model_type in _tree_types or hasattr(model, "feature_importances_"):
            try:
                explainer = shap.TreeExplainer(model)
                self._explainer = explainer
                self._explainer_type = "tree"
                return explainer, "tree"
            except Exception:
                pass

        # Linear models
        _linear_types = {
            "linearregression", "ridge", "lasso", "elasticnet",
            "bayesianridge", "huberregressor",
        }
        if model_type in _linear_types:
            try:
                explainer = shap.LinearExplainer(model, X_background)
                self._explainer = explainer
                self._explainer_type = "linear"
                return explainer, "linear"
            except Exception:
                pass

        # Fallback: KernelExplainer on KMeans background summary
        n_bg = min(50, len(X_background))
        try:
            background = shap.kmeans(X_background, n_bg)
        except Exception:
            background = X_background[:n_bg]
        explainer = shap.KernelExplainer(model.predict, background)
        self._explainer = explainer
        self._explainer_type = "kernel"
        return explainer, "kernel"


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------


def compute_shap(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    max_samples: int = 500,
) -> SHAPResult | None:
    """
    Compute SHAP values for ``model`` on feature matrix ``X``.

    Parameters
    ----------
    model:          Fitted estimator.
    X:              Feature matrix (NumPy array).
    feature_names:  Ordered feature names.
    max_samples:    Subsample cap for background / explain set.

    Returns
    -------
    SHAPResult or None
    """
    return SHAPExplainer(model, feature_names, max_samples).explain(X)


# ---------------------------------------------------------------------------
# SHAP-specific plots
# ---------------------------------------------------------------------------


def plot_shap_summary(
    result: SHAPResult,
    X: np.ndarray,
    max_display: int = 20,
    dpi: int = 150,
    model_name: str = "Model",
) -> Any:
    """
    SHAP beeswarm summary plot (feature impact per sample).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    import shap

    fig, ax = plt.subplots(figsize=(10, max(5, min(max_display, len(result.feature_names)) * 0.4)),
                           dpi=dpi)
    shap.summary_plot(
        result.shap_values,
        X,
        feature_names=result.feature_names,
        max_display=max_display,
        show=False,
        plot_type="dot",
        plot_size=None,
    )
    plt.title(f"SHAP Summary — {model_name}", fontsize=11)
    plt.tight_layout()
    fig = plt.gcf()
    return fig


def plot_shap_bar(
    result: SHAPResult,
    max_display: int = 20,
    dpi: int = 150,
    model_name: str = "Model",
) -> Any:
    """
    SHAP global bar chart — mean absolute SHAP per feature.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    items = sorted(result.mean_abs_shap.items(), key=lambda x: x[1], reverse=True)[:max_display]
    if not items:
        fig, ax = plt.subplots(dpi=dpi)
        ax.set_title("No SHAP data")
        return fig

    names  = [k for k, _ in items]
    values = [v for _, v in items]
    y_pos  = range(len(names))

    fig_h = max(4, len(names) * 0.38)
    fig, ax = plt.subplots(figsize=(9, fig_h), dpi=dpi)
    ax.barh(list(y_pos), values, color="#e67e22", alpha=0.85)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"SHAP Feature Importance (Global) — {model_name}")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return fig
