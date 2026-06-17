"""
team_deep_dive.py — Team deep-dive tab layout.

Displays:
  - A 5-dimension radar (spider) chart for the selected team
    compared to the "average baseline" team
  - A SHAP waterfall chart showing which features drove the
    model's underdog prediction for that team
  - A sentiment timeline for media coverage
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import plotly.graph_objects as go
from dash import dcc, html
from dash.dependencies import Input, Output

import dash_bootstrap_components as dbc

from config import CASE_STUDIES, FEATURE_COLS

# Dimension labels for the radar chart
_DIMENSIONS = list(FEATURE_COLS.keys())  # structural, tactical, leadership, cohesion, contextual


def _build_radar(
    team_scores: dict[str, float],
    baseline_scores: dict[str, float],
    team_name: str,
) -> go.Figure:
    """Build a spider/radar chart comparing team scores vs. baseline.

    Parameters
    ----------
    team_scores:
        {dimension: normalised_score (0-1)} for the selected team.
    baseline_scores:
        {dimension: normalised_score (0-1)} for the average baseline.
    team_name:
        Label for the team trace.
    """
    categories = [d.capitalize() for d in _DIMENSIONS]
    categories_closed = categories + [categories[0]]  # close the polygon

    team_vals = [team_scores.get(d, 0.5) for d in _DIMENSIONS]
    baseline_vals = [baseline_scores.get(d, 0.5) for d in _DIMENSIONS]
    team_closed = team_vals + [team_vals[0]]
    baseline_closed = baseline_vals + [baseline_vals[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=team_closed, theta=categories_closed,
        fill="toself", name=team_name,
        line=dict(color="#E53935", width=2),
        fillcolor="rgba(229,57,53,0.15)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=baseline_closed, theta=categories_closed,
        fill="toself", name="Average baseline",
        line=dict(color="#1976D2", width=2, dash="dash"),
        fillcolor="rgba(25,118,210,0.08)",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=f"5-Dimension Profile — {team_name}",
        template="plotly_white",
        showlegend=True,
        height=420,
    )
    return fig


def _placeholder_radar(team_name: str) -> go.Figure:
    """Return a best-effort radar using real DNA scores, or random if unavailable."""
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        import pandas as pd
        from config import PATHS
        from src.dashboard.components.radar_chart import create_radar_chart
        dna_path = PATHS["processed"] / "dna_scores.csv"
        if dna_path.exists():
            dna_df = pd.read_csv(dna_path)
            return create_radar_chart(team_name, dna_df)
    except Exception:
        pass
    return _build_radar(
        {d: 0.5 for d in _DIMENSIONS},
        {d: 0.5 for d in _DIMENSIONS},
        team_name,
    )


def team_deep_dive_layout() -> html.Div:
    """Return the Team Deep-Dive tab layout (dropdowns + placeholder charts)."""
    team_options = [{"label": cs.name, "value": cs.name} for cs in CASE_STUDIES]
    default_team = CASE_STUDIES[0].name

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2("Team Deep Dive", className="mt-3 mb-1"),
                html.P(
                    "Select a case study team to explore their 5-dimension "
                    "profile, model explanation, and sentiment timeline.",
                    className="text-muted",
                ),
            ])
        ]),

        dbc.Row([
            dbc.Col([
                html.Label("Select Team", className="fw-bold"),
                dcc.Dropdown(
                    id="team-selector",
                    options=team_options,
                    value=default_team,
                    clearable=False,
                    style={"maxWidth": "380px"},
                ),
            ], md=4),
        ], className="mb-3"),

        dbc.Row([
            dbc.Col(
                dcc.Graph(id="radar-chart", figure=_placeholder_radar(default_team)),
                md=6,
            ),
            dbc.Col(
                dcc.Graph(id="shap-waterfall"),
                md=6,
            ),
        ], className="mb-4"),

        dbc.Row([
            dbc.Col(
                dcc.Graph(id="sentiment-timeline"),
                md=12,
            ),
        ]),

        # Team notes card
        dbc.Row([
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader(html.H5("Context Notes", className="mb-0")),
                    dbc.CardBody(html.P(id="team-notes", className="mb-0")),
                ]),
                md=12,
            )
        ], className="mt-2"),
    ])
