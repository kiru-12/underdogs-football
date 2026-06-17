"""
radar_chart.py — Reusable Plotly radar chart for the Underdog DNA Analyzer.

Usage
-----
    from src.dashboard.components.radar_chart import create_radar_chart

    fig = create_radar_chart("Leicester City", dna_df)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ── The 6 DNA dimensions shown on the radar ───────────────────────────────────
# (display_label, column_name_in_dna_scores_csv)
DIMENSIONS: list[tuple[str, str]] = [
    ("Tactical Clarity",    "tactical_clarity_score"),
    ("Clinical Efficiency", "clinical_efficiency_score"),
    ("Cohesion",            "cohesion_retention_score"),
    ("Leadership",          "leadership_quality_score"),
    ("Context",             "contextual_opportunity_score"),
    ("Motivation",          "motivation_culture_score"),
]

# ── BMS-friendly dark-theme colour palette ────────────────────────────────────
_TEAM_COLOUR       = "#00C6FB"   # bright cyan-blue  (highlighted team)
_TEAM_FILL         = "rgba(0,198,251,0.18)"
_AVG_COLOUR        = "#6c757d"   # muted grey        (dataset average)
_AVG_FILL          = "rgba(108,117,125,0.10)"
_BACKGROUND        = "#1a1a2e"   # deep navy
_GRID_COLOUR       = "rgba(255,255,255,0.12)"
_TICK_COLOUR       = "rgba(255,255,255,0.55)"


def create_radar_chart(team_name: str, df: pd.DataFrame) -> go.Figure:
    """Return a Plotly radar figure comparing *team_name* to the dataset average.

    Parameters
    ----------
    team_name : str
        Must match a value in ``df["team"]``.
    df : pd.DataFrame
        DataFrame containing the 6 dimension score columns plus a ``team``
        column.  All score columns are expected in the 0–1 range;
        the chart scales them to 0–100.

    Returns
    -------
    go.Figure
        A dark-themed Plotly radar (scatterpolar) figure with two traces:
        the selected team (cyan) and the dataset average (grey).
    """
    dim_labels  = [d[0] for d in DIMENSIONS]
    dim_cols    = [d[1] for d in DIMENSIONS]

    # ── Extract dimension scores ──────────────────────────────────────────
    available_cols = [c for c in dim_cols if c in df.columns]
    missing_cols   = [c for c in dim_cols if c not in df.columns]

    team_row = df[df["team"] == team_name]

    # Build score vectors (0-100); fall back to 50 for missing columns
    def _get_scores(row_or_series: pd.Series) -> list[float]:
        vals = []
        for col in dim_cols:
            if col in available_cols:
                raw = pd.to_numeric(row_or_series.get(col, np.nan), errors="coerce")
                vals.append(float(np.nan_to_num(raw, nan=0.5)) * 100)
            else:
                vals.append(50.0)   # neutral fill for missing dimension
        return vals

    if team_row.empty:
        team_scores = [50.0] * len(DIMENSIONS)
    else:
        team_scores = _get_scores(team_row.iloc[0])

    # Dataset average — compute over numeric columns only
    avg_scores: list[float] = []
    for col in dim_cols:
        if col in available_cols:
            col_mean = pd.to_numeric(df[col], errors="coerce").mean()
            avg_scores.append(float(np.nan_to_num(col_mean, nan=0.5)) * 100)
        else:
            avg_scores.append(50.0)

    # Close the polygon
    labels_closed = dim_labels + [dim_labels[0]]
    team_closed   = team_scores + [team_scores[0]]
    avg_closed    = avg_scores  + [avg_scores[0]]

    # ── Build figure ──────────────────────────────────────────────────────
    fig = go.Figure()

    # Dataset average trace (drawn first so it sits behind)
    fig.add_trace(go.Scatterpolar(
        r=avg_closed,
        theta=labels_closed,
        fill="toself",
        name="Dataset Average",
        line=dict(color=_AVG_COLOUR, width=2, dash="dash"),
        fillcolor=_AVG_FILL,
        hovertemplate="%{theta}: %{r:.1f}<extra>Average</extra>",
    ))

    # Selected team trace
    fig.add_trace(go.Scatterpolar(
        r=team_closed,
        theta=labels_closed,
        fill="toself",
        name=team_name,
        line=dict(color=_TEAM_COLOUR, width=3),
        fillcolor=_TEAM_FILL,
        hovertemplate="%{theta}: %{r:.1f}<extra>" + team_name + "</extra>",
        marker=dict(size=7, color=_TEAM_COLOUR),
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>{team_name}</b> — Underdog DNA",
            font=dict(size=16, color="#ffffff"),
            x=0.5,
        ),
        polar=dict(
            bgcolor=_BACKGROUND,
            angularaxis=dict(
                tickfont=dict(size=11, color="#e0e0e0"),
                linecolor=_GRID_COLOUR,
                gridcolor=_GRID_COLOUR,
            ),
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[20, 40, 60, 80, 100],
                tickfont=dict(size=9, color=_TICK_COLOUR),
                gridcolor=_GRID_COLOUR,
                linecolor=_GRID_COLOUR,
            ),
        ),
        paper_bgcolor=_BACKGROUND,
        plot_bgcolor=_BACKGROUND,
        legend=dict(
            font=dict(color="#e0e0e0", size=11),
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(255,255,255,0.15)",
            borderwidth=1,
            x=0.5,
            xanchor="center",
            y=-0.15,
            orientation="h",
        ),
        margin=dict(l=55, r=55, t=65, b=55),
        height=400,
    )

    return fig
