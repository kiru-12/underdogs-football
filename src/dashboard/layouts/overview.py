"""
overview.py — Overview tab layout.

Shows a world map (choropleth/scatter_geo) and an interactive timeline
of all 9 underdog case studies, with a summary stats panel.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import dcc, html

import dash_bootstrap_components as dbc

from config import CASE_STUDIES

# Approximate country centroids for the scatter-geo map
_TEAM_COORDS = {
    "Leicester City":     {"lat": 52.62, "lon": -1.14, "country": "England"},
    "Morocco":            {"lat": 31.79, "lon": -7.09, "country": "Morocco"},
    "Bayer Leverkusen":   {"lat": 51.03, "lon": 7.00,  "country": "Germany"},
    "Greece":             {"lat": 39.07, "lon": 21.82, "country": "Greece"},
    "FC Porto":           {"lat": 41.16, "lon": -8.58, "country": "Portugal"},
    "Denmark":            {"lat": 56.26, "lon": 9.50,  "country": "Denmark"},
    "Iceland":            {"lat": 64.96, "lon": -19.02,"country": "Iceland"},
    "South Korea":        {"lat": 35.91, "lon": 127.77,"country": "South Korea"},
    "Nottingham Forest":  {"lat": 52.93, "lon": -1.13, "country": "England"},
}


def _build_map() -> go.Figure:
    """Build a scatter_geo figure of all case study locations."""
    rows = []
    for cs in CASE_STUDIES:
        coords = _TEAM_COORDS.get(cs.name, {"lat": 0, "lon": 0, "country": "Unknown"})
        rows.append({
            "team": cs.name,
            "season": cs.season,
            "competition": cs.league,
            "type": cs.competition_type,
            "notes": cs.notes[:120] + "…" if len(cs.notes) > 120 else cs.notes,
            **coords,
        })
    df = pd.DataFrame(rows)

    fig = px.scatter_geo(
        df,
        lat="lat",
        lon="lon",
        hover_name="team",
        hover_data={"season": True, "competition": True, "lat": False, "lon": False},
        color="type",
        size_max=18,
        projection="natural earth",
        title="Underdog Success Stories — World Map",
        color_discrete_map={"league": "#1976D2", "tournament": "#E53935"},
    )
    fig.update_traces(marker=dict(size=14, opacity=0.85))
    fig.update_layout(
        template="plotly_white",
        legend_title="Competition Type",
        margin=dict(l=0, r=0, t=40, b=0),
        height=420,
    )
    return fig


def _build_timeline() -> go.Figure:
    """Horizontal timeline of underdog runs."""
    rows = []
    for cs in CASE_STUDIES:
        year = int(cs.season.split("-")[0])
        rows.append({"team": cs.name, "year": year, "competition": cs.league})
    df = pd.DataFrame(rows).sort_values("year")

    fig = px.scatter(
        df,
        x="year",
        y="team",
        color="competition",
        hover_name="team",
        hover_data={"year": True, "competition": True},
        title="Underdog Timeline",
        size_max=14,
    )
    fig.update_traces(marker=dict(size=14))
    fig.update_layout(
        template="plotly_white",
        xaxis_title="Year",
        yaxis_title="",
        height=380,
        showlegend=True,
    )
    return fig


def overview_layout() -> html.Div:
    """Return the Overview tab layout."""
    return html.Div([
        dbc.Row([
            dbc.Col([
                html.H2("Underdog Football — Case Studies Overview", className="mt-3 mb-1"),
                html.P(
                    "Explore the 9 historical underdog case studies that form the "
                    "foundation of this analysis. Select a team to drill down.",
                    className="text-muted",
                ),
            ])
        ]),

        dbc.Row([
            dbc.Col(dcc.Graph(id="map-fig", figure=_build_map()), md=7),
            dbc.Col(dcc.Graph(id="timeline-fig", figure=_build_timeline()), md=5),
        ], className="mb-4"),

        dbc.Row([
            dbc.Col([
                html.H4("Case Studies"),
                dbc.Table(
                    [
                        html.Thead(html.Tr([
                            html.Th("Team"), html.Th("Season"),
                            html.Th("Competition"), html.Th("Type"),
                        ])),
                        html.Tbody([
                            html.Tr([
                                html.Td(html.B(cs.name)),
                                html.Td(cs.season),
                                html.Td(cs.league),
                                html.Td(
                                    dbc.Badge(
                                        cs.competition_type,
                                        color="primary" if cs.competition_type == "league" else "danger",
                                    )
                                ),
                            ])
                            for cs in CASE_STUDIES
                        ]),
                    ],
                    bordered=True, hover=True, responsive=True, striped=True, size="sm",
                ),
            ])
        ]),
    ])
