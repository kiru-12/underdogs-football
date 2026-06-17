"""
app.py — Plotly Dash application: ⚽ Football Underdog DNA Analyzer

Layout
------
  Sidebar   — team dropdown + quick-stats card
  Panel 1   — Radar chart: team DNA vs dataset average (6 dimensions)
  Panel 2   — Bar chart: top-10 most important features (XGBoost importances)
  Panel 3   — Scatter: xG overperformance vs squad value, coloured by cluster
  Panel 4   — Leaderboard table: all teams ranked by DNA score

Run
---
    python src/dashboard/app.py
    → http://localhost:8050
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, dash_table, dcc, html

from config import CASE_STUDIES, PATHS
from src.dashboard.components.radar_chart import create_radar_chart

# ── Load data at startup (9 rows — instant) ───────────────────────────────────

def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


_features_df = _load_csv(PATHS["processed"] / "features.csv")
_dna_df      = _load_csv(PATHS["processed"] / "dna_scores.csv")
_cluster_df  = _load_csv(PATHS["processed"] / "cluster_results.csv")

# Merge cluster column into features if available
if not _cluster_df.empty and "cluster" in _cluster_df.columns:
    _features_df = _features_df.merge(
        _cluster_df[["team", "season", "cluster"]].drop_duplicates(),
        on=["team", "season"], how="left",
    )
    if "cluster" not in _features_df.columns:
        _features_df["cluster"] = 0

# Merge DNA dimension scores into features for scatter annotations
_DNA_SCORE_COLS = [
    "underdog_dna_score", "dna_rank",
    "tactical_clarity_score", "clinical_efficiency_score",
    "cohesion_retention_score", "leadership_quality_score",
    "contextual_opportunity_score", "motivation_culture_score",
]
if not _dna_df.empty:
    _merge_cols = ["team", "season"] + [c for c in _DNA_SCORE_COLS if c in _dna_df.columns]
    _features_df = _features_df.merge(
        _dna_df[_merge_cols].drop_duplicates(subset=["team", "season"]),
        on=["team", "season"], how="left",
        suffixes=("", "_dna"),
    )

# ── Feature importances from saved XGBoost model ─────────────────────────────

def _load_feature_importances() -> pd.DataFrame:
    model_path = PATHS["models"] / "xgboost_model.pkl"
    if not model_path.exists():
        return pd.DataFrame(columns=["feature", "importance"])
    try:
        artefact    = joblib.load(model_path)
        model       = artefact["model"]
        feat_cols   = artefact.get("feature_cols", [])
        importances = model.feature_importances_
        df = (
            pd.DataFrame({"feature": feat_cols, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(10)
        )
        return df
    except Exception:
        return pd.DataFrame(columns=["feature", "importance"])


_importance_df = _load_feature_importances()

# ── Team list for the dropdown ────────────────────────────────────────────────

_TEAM_OPTIONS = [{"label": cs.name, "value": cs.name} for cs in CASE_STUDIES]
_DEFAULT_TEAM = CASE_STUDIES[0].name   # Leicester City

# ── Cluster colour map (up to 8 clusters) ────────────────────────────────────
_CLUSTER_COLOURS = {
    0: "#00C6FB", 1: "#43E97B", 2: "#FA8231",
    3: "#A55EEA", 4: "#FC5C7D", 5: "#F7971E",
    6: "#4facfe", 7: "#f093fb",
}

# ── Styles ────────────────────────────────────────────────────────────────────
_BG      = "#1a1a2e"
_CARD_BG = "#16213e"
_ACCENT  = "#00C6FB"

_card_style = {
    "backgroundColor": _CARD_BG,
    "border": "1px solid rgba(255,255,255,0.1)",
    "borderRadius": "8px",
    "padding": "16px",
    "height": "100%",
}

# ── Chart builders ────────────────────────────────────────────────────────────

def _build_importance_bar() -> go.Figure:
    if _importance_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="Model not yet trained — run feature_importance.py",
                           x=0.5, y=0.5, showarrow=False,
                           font=dict(color="#aaa", size=13))
    else:
        df = _importance_df.copy()
        fig = go.Figure(go.Bar(
            x=df["importance"],
            y=df["feature"],
            orientation="h",
            marker=dict(
                color=df["importance"],
                colorscale=[[0, "#0f3460"], [1, _ACCENT]],
                showscale=False,
            ),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ))
        fig.update_layout(yaxis=dict(autorange="reversed"))

    fig.update_layout(
        title=dict(text="Top 10 Feature Importances (XGBoost)", font=dict(color="#fff", size=14)),
        paper_bgcolor=_CARD_BG,
        plot_bgcolor=_CARD_BG,
        font=dict(color="#e0e0e0"),
        xaxis=dict(title="Importance", gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        margin=dict(l=10, r=10, t=45, b=10),
        height=350,
    )
    return fig


def _build_scatter() -> go.Figure:
    df = _features_df.copy()
    if df.empty:
        return go.Figure()

    # Use squad_value_vs_league_avg on x (available); xg_overperformance on y
    x_col = "squad_value_vs_league_avg"
    y_col = "manager_stability_score"   # fallback if xg_overperformance all-NaN

    if "xg_overperformance" in df.columns and df["xg_overperformance"].notna().sum() >= 2:
        y_col = "xg_overperformance"

    cluster_col = "cluster" if "cluster" in df.columns else None

    fig = go.Figure()
    clusters = sorted(df[cluster_col].dropna().unique()) if cluster_col else [None]

    for cl in clusters:
        sub = df[df[cluster_col] == cl] if cluster_col else df
        colour = _CLUSTER_COLOURS.get(int(cl) if cl is not None else 0, _ACCENT)
        fig.add_trace(go.Scatter(
            x=pd.to_numeric(sub[x_col], errors="coerce"),
            y=pd.to_numeric(sub[y_col], errors="coerce"),
            mode="markers+text",
            name=f"Cluster {int(cl)}" if cl is not None else "All",
            text=sub["team"].str.split().str[0],   # first word for brevity
            textposition="top center",
            textfont=dict(size=9, color="#ccc"),
            marker=dict(size=14, color=colour, line=dict(width=1, color="#fff")),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"{x_col}: %{{x:.2f}}<br>"
                f"{y_col}: %{{y:.2f}}<extra></extra>"
            ),
            customdata=sub[["team"]].values,
        ))

    fig.update_layout(
        title=dict(
            text=f"{y_col.replace('_',' ').title()} vs Squad Value Ratio",
            font=dict(color="#fff", size=14),
        ),
        paper_bgcolor=_CARD_BG,
        plot_bgcolor=_CARD_BG,
        font=dict(color="#e0e0e0"),
        xaxis=dict(title=x_col.replace("_", " ").title(),
                   gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.2)"),
        yaxis=dict(title=y_col.replace("_", " ").title(),
                   gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.2)"),
        legend=dict(font=dict(color="#e0e0e0"), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=45, b=10),
        height=350,
    )
    return fig


def _build_leaderboard() -> dash_table.DataTable:
    if _dna_df.empty or "underdog_dna_score" not in _dna_df.columns:
        cols = ["team", "season", "underdog_dna_score", "dna_rank"]
        data = []
    else:
        display_cols = [c for c in ["dna_rank", "team", "season", "underdog_dna_score"] if c in _dna_df.columns]
        df = (
            _dna_df[display_cols]
            .copy()
            .sort_values("dna_rank" if "dna_rank" in display_cols else "underdog_dna_score",
                         ascending=True if "dna_rank" in display_cols else False)
        )
        if "underdog_dna_score" in df.columns:
            df["underdog_dna_score"] = df["underdog_dna_score"].round(2)
        cols   = display_cols
        data   = df.to_dict("records")

    return dash_table.DataTable(
        id="leaderboard-table",
        columns=[{"name": c.replace("_", " ").title(), "id": c} for c in cols],
        data=data,
        sort_action="native",
        style_table={"overflowX": "auto"},
        style_header={
            "backgroundColor": "#0f3460",
            "color": _ACCENT,
            "fontWeight": "bold",
            "border": "1px solid rgba(255,255,255,0.1)",
            "fontSize": "13px",
        },
        style_data={
            "backgroundColor": _CARD_BG,
            "color": "#e0e0e0",
            "border": "1px solid rgba(255,255,255,0.07)",
            "fontSize": "13px",
        },
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#1a2744"},
        ],
        page_size=15,
    )


# ── App initialisation ────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="⚽ Football Underdog DNA Analyzer",
    suppress_callback_exceptions=True,
)
server = app.server   # for gunicorn / deployment

# ── Layout ────────────────────────────────────────────────────────────────────

_sidebar = dbc.Col(
    width=2,
    style={"backgroundColor": _CARD_BG, "minHeight": "100vh",
           "padding": "20px 14px", "borderRight": "1px solid rgba(255,255,255,0.08)"},
    children=[
        html.H6("SELECT TEAM", style={"color": _ACCENT, "letterSpacing": "1px",
                                       "fontSize": "11px", "marginBottom": "8px"}),
        dcc.Dropdown(
            id="team-selector",
            options=_TEAM_OPTIONS,
            value=_DEFAULT_TEAM,
            clearable=False,
            style={"fontSize": "13px"},
        ),
        html.Hr(style={"borderColor": "rgba(255,255,255,0.1)", "margin": "18px 0"}),
        html.Div(id="team-stats-card"),
    ],
)

app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": _BG, "padding": 0, "fontFamily": "Inter, sans-serif"},
    children=[
        # ── Header ────────────────────────────────────────────────────────
        dbc.Row(
            dbc.Col(html.Div(
                style={"padding": "18px 28px", "borderBottom": "1px solid rgba(255,255,255,0.08)"},
                children=[
                    html.H3(
                        "⚽ Football Underdog DNA Analyzer",
                        style={"color": "#ffffff", "margin": 0, "fontWeight": 700},
                    ),
                    html.Small(
                        "What common qualities allow underdog teams to beat the odds?",
                        style={"color": "#aaa"},
                    ),
                ],
            )),
        ),

        # ── Main content ──────────────────────────────────────────────────
        dbc.Row([
            # Sidebar
            _sidebar,

            # 4-panel grid
            dbc.Col(width=10, style={"padding": "20px"}, children=[
                # Row 1 — Radar + Feature Importance
                dbc.Row([
                    dbc.Col(width=5, children=[
                        html.Div(style=_card_style, children=[
                            dcc.Graph(id="radar-chart", config={"displayModeBar": False}),
                        ]),
                    ]),
                    dbc.Col(width=7, children=[
                        html.Div(style=_card_style, children=[
                            dcc.Graph(id="importance-bar",
                                      figure=_build_importance_bar(),
                                      config={"displayModeBar": False}),
                        ]),
                    ]),
                ], className="g-3 mb-3"),

                # Row 2 — Scatter + Leaderboard
                dbc.Row([
                    dbc.Col(width=6, children=[
                        html.Div(style=_card_style, children=[
                            dcc.Graph(id="cluster-scatter",
                                      figure=_build_scatter(),
                                      config={"displayModeBar": False}),
                        ]),
                    ]),
                    dbc.Col(width=6, children=[
                        html.Div(style={**_card_style, "overflowY": "auto"}, children=[
                            html.H6("DNA Score Leaderboard",
                                    style={"color": _ACCENT, "marginBottom": "12px",
                                           "fontSize": "13px", "letterSpacing": "0.5px"}),
                            _build_leaderboard(),
                        ]),
                    ]),
                ], className="g-3"),
            ]),
        ]),
    ],
)

# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("radar-chart",     "figure"),
    Output("team-stats-card", "children"),
    Input("team-selector",    "value"),
)
def update_team_panel(team_name: str):
    # ── Radar chart ───────────────────────────────────────────────────────
    if _dna_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="Run dna_score.py to generate DNA scores",
                           x=0.5, y=0.5, showarrow=False,
                           font=dict(color="#aaa", size=12))
        fig.update_layout(paper_bgcolor=_CARD_BG, plot_bgcolor=_CARD_BG, height=400)
    else:
        fig = create_radar_chart(team_name, _dna_df)

    # ── Sidebar stats card ────────────────────────────────────────────────
    cs_match = next((cs for cs in CASE_STUDIES if cs.name == team_name), None)
    dna_row  = (
        _dna_df[_dna_df["team"] == team_name].iloc[0]
        if not _dna_df.empty and team_name in _dna_df["team"].values
        else None
    )

    dna_score = (
        f"{dna_row['underdog_dna_score']:.1f}" if dna_row is not None
        and "underdog_dna_score" in dna_row and pd.notna(dna_row["underdog_dna_score"])
        else "—"
    )
    dna_rank = (
        f"#{int(dna_row['dna_rank'])}" if dna_row is not None
        and "dna_rank" in dna_row and pd.notna(dna_row["dna_rank"])
        else "—"
    )

    def _stat(label: str, value: str) -> html.Div:
        return html.Div([
            html.Small(label, style={"color": "#888", "fontSize": "10px",
                                      "letterSpacing": "0.5px", "display": "block"}),
            html.Span(value, style={"color": "#fff", "fontSize": "15px", "fontWeight": 600}),
        ], style={"marginBottom": "10px"})

    season  = cs_match.season  if cs_match else "—"
    league  = cs_match.league  if cs_match else "—"
    notes   = cs_match.notes[:120] + "…" if cs_match and len(cs_match.notes) > 120 else (cs_match.notes if cs_match else "")

    card_children = [
        _stat("SEASON",    season),
        _stat("COMPETITION", league[:22] + "…" if len(league) > 22 else league),
        _stat("DNA SCORE", dna_score),
        _stat("DNA RANK",  dna_rank),
        html.Hr(style={"borderColor": "rgba(255,255,255,0.08)", "margin": "10px 0"}),
        html.P(notes, style={"color": "#aaa", "fontSize": "11px", "lineHeight": "1.5"}),
    ]

    return fig, card_children


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
