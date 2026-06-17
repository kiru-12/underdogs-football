"""
model_insights.py — Model insights tab layout.

Displays:
  - Global feature importance bar chart (loaded from xgboost_model.pkl)
  - Cluster scatter plot (loaded from cluster_results.csv)
  - Cross-validation metric summary cards
"""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html
import dash_bootstrap_components as dbc

from config import ALL_FEATURE_COLS, FEATURE_COLS, PATHS

_CLUSTER_COLOURS = [
    "#00C6FB", "#43E97B", "#FA8231", "#A55EEA",
    "#FC5C7D", "#F7971E", "#4facfe", "#f093fb",
]
_CARD_BG = "#16213e"
_BG = "#1a1a2e"


def _load_importance() -> go.Figure:
    """Load feature importances from the saved XGBoost model."""
    model_path = PATHS["models"] / "xgboost_model.pkl"
    if not model_path.exists():
        return _empty_fig("Run feature_importance.py to generate model")
    try:
        art = joblib.load(model_path)
        model = art["model"]
        cols = art.get("feature_cols", [])
        df = (
            pd.DataFrame({"feature": cols, "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .head(10)
        )
        fig = go.Figure(go.Bar(
            x=df["importance"], y=df["feature"], orientation="h",
            marker=dict(color=df["importance"], colorscale=[[0, "#0f3460"], [1, "#00C6FB"]],
                        showscale=False),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ))
        fig.update_layout(yaxis=dict(autorange="reversed"))
    except Exception as exc:
        return _empty_fig(f"Could not load model: {exc}")

    fig.update_layout(
        title=dict(text="Top Feature Importances (XGBoost)", font=dict(color="#fff", size=14)),
        paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG,
        font=dict(color="#e0e0e0"),
        xaxis=dict(title="Importance", gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        margin=dict(l=10, r=10, t=45, b=10), height=400,
    )
    return fig


def _load_cluster_scatter() -> go.Figure:
    """Build cluster scatter from cluster_results.csv."""
    path = PATHS["processed"] / "cluster_results.csv"
    if not path.exists():
        return _empty_fig("Run clustering.py to generate cluster results")
    df = pd.read_csv(path)
    if "cluster" not in df.columns:
        return _empty_fig("cluster column missing from cluster_results.csv")

    fig = go.Figure()
    for cl in sorted(df["cluster"].dropna().unique()):
        sub = df[df["cluster"] == cl]
        colour = _CLUSTER_COLOURS[int(cl) % len(_CLUSTER_COLOURS)]
        x_col = "squad_value_vs_league_avg" if "squad_value_vs_league_avg" in df.columns else df.select_dtypes("number").columns[0]
        y_col = "manager_stability_score" if "manager_stability_score" in df.columns else df.select_dtypes("number").columns[1]
        fig.add_trace(go.Scatter(
            x=pd.to_numeric(sub[x_col], errors="coerce"),
            y=pd.to_numeric(sub[y_col], errors="coerce"),
            mode="markers+text",
            name=f"Cluster {int(cl)}",
            text=sub["team"].str.split().str[0] if "team" in sub.columns else None,
            textposition="top center",
            textfont=dict(size=9, color="#ccc"),
            marker=dict(size=14, color=colour, line=dict(width=1, color="#fff")),
            hovertemplate="<b>%{text}</b><br>x: %{x:.2f}<br>y: %{y:.2f}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text="Underdog Archetypes — Cluster Scatter", font=dict(color="#fff", size=14)),
        paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG,
        font=dict(color="#e0e0e0"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        legend=dict(font=dict(color="#e0e0e0"), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=45, b=10), height=400,
    )
    return fig


def _empty_fig(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, showarrow=False,
                       font=dict(color="#aaa", size=12))
    fig.update_layout(paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG, height=400)
    return fig


def _placeholder_importance() -> go.Figure:
    """Placeholder feature importance chart with dummy equal weights."""
    import numpy as np

    n = min(15, len(ALL_FEATURE_COLS))
    features = ALL_FEATURE_COLS[:n]
    values = np.linspace(0.02, 0.15, n)[::-1]

    # Colour-code by dimension
    dim_colours = {
        "structural": "#1976D2",
        "tactical":   "#E53935",
        "leadership": "#388E3C",
        "cohesion":   "#F57C00",
        "contextual": "#7B1FA2",
    }
    colours = []
    for feat in features:
        for dim, cols in FEATURE_COLS.items():
            if feat in cols:
                colours.append(dim_colours[dim])
                break
        else:
            colours.append("#9E9E9E")

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker_color=colours,
    ))
    fig.update_layout(
        title="Feature Importance — Mean |SHAP| (placeholder)",
        xaxis_title="Mean |SHAP| value",
        yaxis_title="",
        template="plotly_white",
        height=480,
    )
    return fig


def _placeholder_cluster() -> go.Figure:
    """Placeholder UMAP cluster scatter with random positions."""
    import numpy as np

    np.random.seed(42)
    n = 9  # one point per case study
    from config import CASE_STUDIES

    x = np.random.randn(n)
    y = np.random.randn(n)
    labels = [cs.name for cs in CASE_STUDIES]
    clusters = ["Archetype A", "Archetype B", "Archetype C", "Archetype A",
                "Archetype B", "Archetype C", "Archetype A", "Archetype B", "Archetype C"]

    fig = go.Figure(go.Scatter(
        x=x, y=y,
        mode="markers+text",
        text=labels,
        textposition="top center",
        marker=dict(
            size=14,
            color=[{"Archetype A": 0, "Archetype B": 1, "Archetype C": 2}[c] for c in clusters],
            colorscale="Viridis",
            showscale=False,
        ),
    ))
    fig.update_layout(
        title="Underdog Archetypes — UMAP Projection (placeholder)",
        xaxis_title="UMAP-1",
        yaxis_title="UMAP-2",
        template="plotly_white",
        height=420,
    )
    return fig


def _metric_card(title: str, value: str, colour: str = "primary") -> dbc.Col:
    return dbc.Col(
        dbc.Card([
            dbc.CardBody([
                html.H6(title, className="card-subtitle text-muted"),
                html.H3(value, className=f"text-{colour} mb-0"),
            ])
        ], className="text-center"),
        md=3,
    )


def model_insights_layout() -> html.Div:
    """Return the Model Insights tab layout."""
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2("Model Insights", className="mt-3 mb-1"),
                html.P(
                    "Global feature importance (SHAP), underdog archetypes (UMAP clustering), "
                    "and cross-validation performance metrics.",
                    className="text-muted",
                ),
            ])
        ]),

        # CV metric cards
        dbc.Row([
            _metric_card("ROC-AUC", "—", "primary"),
            _metric_card("PR-AUC", "—", "success"),
            _metric_card("F1 Score", "—", "warning"),
            _metric_card("Clusters Found", "—", "info"),
        ], id="metric-cards", className="mb-4"),

        # Feature importance + cluster scatter
        dbc.Row([
            dbc.Col(
                dcc.Graph(id="importance-chart", figure=_load_importance()),
                md=6,
            ),
            dbc.Col(
                dcc.Graph(id="cluster-scatter", figure=_load_cluster_scatter()),
                md=6,
            ),
        ], className="mb-4"),

        # Legend: dimension colour key
        dbc.Row([
            dbc.Col([
                html.H5("Feature Dimension Legend"),
                html.Div([
                    dbc.Badge("Structural",  color="primary",  className="me-2"),
                    dbc.Badge("Tactical",    color="danger",   className="me-2"),
                    dbc.Badge("Leadership",  color="success",  className="me-2"),
                    dbc.Badge("Cohesion",    color="warning",  className="me-2"),
                    dbc.Badge("Contextual",  color="secondary", className="me-2"),
                ])
            ])
        ]),
    ])
