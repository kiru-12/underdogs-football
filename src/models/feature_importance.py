"""
feature_importance.py — SHAP-based feature importance and explainability.

Provides:
  - compute_shap_values()    Global SHAP values for the full dataset
  - shap_for_team()          Per-team (single-instance) SHAP waterfall
  - plot_shap_summary()      Beeswarm / bar summary plot (Plotly)
  - plot_shap_waterfall()    Waterfall plot for a single prediction (Plotly)

Usage
-----
    from src.models.feature_importance import compute_shap_values, plot_shap_summary

    shap_values, explainer = compute_shap_values(classifier, X_train, X_test)
    fig = plot_shap_summary(shap_values, X_test, classifier.feature_cols)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap

from config import MODEL_PARAMS

logger = logging.getLogger(__name__)

_SHAP_PARAMS = MODEL_PARAMS["shap"]


def compute_shap_values(
    classifier,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> tuple[np.ndarray, shap.Explainer]:
    """Compute SHAP values for *X_explain* using the fitted *classifier*.

    Parameters
    ----------
    classifier:
        A fitted UnderdogClassifier instance.
    X_background:
        Background dataset used to initialise the SHAP explainer
        (typically X_train, subsampled for speed).
    X_explain:
        Dataset to explain (typically X_test or full dataset).

    Returns
    -------
    shap_values:
        numpy array of shape (n_samples, n_features).
    explainer:
        The fitted shap.Explainer object (for later use).
    """
    feature_cols = classifier.feature_cols
    clf_step = classifier.pipeline.named_steps["clf"]

    # Subsample background for speed
    n_bg = min(_SHAP_PARAMS["n_background_samples"], len(X_background))
    X_bg = X_background[feature_cols].sample(n=n_bg, random_state=42)

    # Use TreeExplainer for tree-based models (XGBoost, RandomForest)
    try:
        explainer = shap.TreeExplainer(clf_step, data=X_bg)
    except Exception:
        logger.warning("TreeExplainer failed; falling back to KernelExplainer.")
        predict_fn = lambda x: classifier.pipeline.predict_proba(
            pd.DataFrame(x, columns=feature_cols)
        )[:, 1]
        explainer = shap.KernelExplainer(predict_fn, X_bg)

    shap_values = explainer.shap_values(X_explain[feature_cols])

    # For binary classifiers, TreeExplainer may return a list [neg, pos]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    logger.info("SHAP values computed for %d samples.", len(X_explain))
    return shap_values, explainer


def shap_for_team(
    team_row: pd.Series,
    classifier,
    explainer: shap.Explainer,
) -> pd.Series:
    """Return a named Series of SHAP values for a single team row.

    Parameters
    ----------
    team_row:
        Single-row Series (or 1-row DataFrame row) with feature values.
    classifier:
        Fitted UnderdogClassifier.
    explainer:
        Pre-fitted SHAP explainer.

    Returns
    -------
    pd.Series indexed by feature name.
    """
    feature_cols = classifier.feature_cols
    X = pd.DataFrame([team_row[feature_cols]])
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1]
    return pd.Series(values[0], index=feature_cols).sort_values(key=abs, ascending=False)


def plot_shap_summary(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature_cols: list[str],
    max_display: Optional[int] = None,
) -> go.Figure:
    """Build a horizontal bar chart of mean |SHAP| values (global importance).

    Parameters
    ----------
    shap_values:
        Array of shape (n_samples, n_features).
    X:
        Feature DataFrame aligned with shap_values.
    feature_cols:
        Ordered list of feature column names.
    max_display:
        Maximum number of features to show.
    """
    max_display = max_display or _SHAP_PARAMS["plot_max_display"]
    mean_abs = pd.Series(
        np.abs(shap_values).mean(axis=0), index=feature_cols
    ).sort_values(ascending=True).tail(max_display)

    fig = go.Figure(
        go.Bar(
            x=mean_abs.values,
            y=mean_abs.index,
            orientation="h",
            marker_color="steelblue",
        )
    )
    fig.update_layout(
        title="Feature Importance — Mean |SHAP| Value",
        xaxis_title="Mean |SHAP| value",
        yaxis_title="Feature",
        height=max(400, max_display * 28),
        template="plotly_white",
    )
    return fig


def plot_shap_waterfall(
    team_name: str,
    shap_series: pd.Series,
    base_value: float,
    max_display: Optional[int] = None,
) -> go.Figure:
    """Build a waterfall chart showing feature contributions for a single team.

    Parameters
    ----------
    team_name:
        Display name for the chart title.
    shap_series:
        Series of SHAP values indexed by feature name (from shap_for_team()).
    base_value:
        Expected model output (explainer.expected_value).
    max_display:
        Number of top features to display.
    """
    max_display = max_display or _SHAP_PARAMS["plot_max_display"]
    top = shap_series.reindex(shap_series.abs().sort_values(ascending=False).index).head(max_display)

    colors = ["#d73027" if v > 0 else "#4575b4" for v in top.values]

    fig = go.Figure(
        go.Waterfall(
            name="SHAP",
            orientation="h",
            measure=["relative"] * len(top),
            y=top.index.tolist(),
            x=top.values.tolist(),
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            decreasing={"marker": {"color": "#4575b4"}},
            increasing={"marker": {"color": "#d73027"}},
        )
    )
    fig.update_layout(
        title=f"SHAP Waterfall — {team_name}",
        xaxis_title="SHAP value (impact on model output)",
        template="plotly_white",
        height=max(400, len(top) * 32),
    )
    return fig
