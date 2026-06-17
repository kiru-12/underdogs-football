"""
config.py — Central configuration for the underdog-football project.

Structure
---------
  CaseStudy         dataclass: typed representation of each historical underdog instance
  CASE_STUDIES      list of all 9 underdog case studies
  PATHS             file-system paths for data I/O
  FEATURE_COLS      column name lists for each of the 5 feature dimensions
  ALL_FEATURE_COLS  flattened list of every feature column (convenience)
  MODEL_PARAMS      hyperparameter dictionaries for ML models
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ===========================================================
# Root & data paths
# ===========================================================

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"

PATHS: dict[str, Path] = {
    "raw":       DATA_DIR / "raw",
    "processed": DATA_DIR / "processed",
    "models":    DATA_DIR / "models",
}

# ===========================================================
# Case study dataclass
# ===========================================================

@dataclass
class CaseStudy:
    """Single underdog case study."""

    name: str              # Team name
    league: str            # Competition / league name
    season: str            # Season identifier, e.g. "2015-16" or "2022"
    competition_type: str  # "league" | "tournament"
    notes: str = ""        # Optional context / narrative notes


# ===========================================================
# Historical underdog case studies
# ===========================================================

CASE_STUDIES: list[CaseStudy] = [
    CaseStudy(
        name="Leicester City",
        league="English Premier League",
        season="2015-16",
        competition_type="league",
        notes=(
            "5000-1 pre-season odds. Won the Premier League title under Claudio Ranieri "
            "with a compact defensive block, rapid counter-attack, and elite individual "
            "performances from Vardy and Mahrez."
        ),
    ),
    CaseStudy(
        name="Morocco",
        league="FIFA World Cup",
        season="2022",
        competition_type="tournament",
        notes=(
            "First African and Arab nation to reach a World Cup semi-final. "
            "Eliminated Belgium, Spain, and Portugal. Built on defensive solidity, "
            "collective pressing, and exceptional set-piece organisation under Walid Regragui."
        ),
    ),
    CaseStudy(
        name="Bayer Leverkusen",
        league="Bundesliga",
        season="2023-24",
        competition_type="league",
        notes=(
            "Went the entire Bundesliga season unbeaten — the first team in German top-flight "
            "history to do so. Xabi Alonso's side combined high pressing, positional play, "
            "and a remarkable ability to score late goals ('Neverkusen' narrative reversed)."
        ),
    ),
    CaseStudy(
        name="Greece",
        league="UEFA European Championship",
        season="2004",
        competition_type="tournament",
        notes=(
            "80-1 outsiders. Won Euro 2004 under Otto Rehhagel with deep defensive shape, "
            "set-piece efficiency, and exceptional team spirit. Beat hosts Portugal twice."
        ),
    ),
    CaseStudy(
        name="FC Porto",
        league="UEFA Champions League",
        season="2003-04",
        competition_type="tournament",
        notes=(
            "Eliminated Manchester United, Lyon, and Monaco en route to the UCL title. "
            "José Mourinho's Porto relied on collective organisation, high energy pressing, "
            "and a closely-knit squad with exceptional tactical discipline."
        ),
    ),
    CaseStudy(
        name="Denmark",
        league="UEFA European Championship",
        season="1992",
        competition_type="tournament",
        notes=(
            "Entered the tournament as a late replacement after Yugoslavia's disqualification. "
            "Won Euro 1992 beating Germany in the final despite minimal preparation time."
        ),
    ),
    CaseStudy(
        name="Iceland",
        league="UEFA European Championship",
        season="2016",
        competition_type="tournament",
        notes=(
            "Population ~336,000 — the smallest nation ever to qualify for a major tournament. "
            "Reached the quarter-finals, famously eliminating England in the Round of 16."
        ),
    ),
    CaseStudy(
        name="South Korea",
        league="FIFA World Cup",
        season="2002",
        competition_type="tournament",
        notes=(
            "Co-hosts who reached the semi-finals under Guus Hiddink. Eliminated Portugal, "
            "Spain, and Italy. Achieved through intensive fitness conditioning, pressing, "
            "and extraordinary collective team spirit."
        ),
    ),
    CaseStudy(
        name="Nottingham Forest",
        league="English First Division / European Cup",
        season="1977-80",
        competition_type="league",
        notes=(
            "Promoted from Division Two in 1977. Won the First Division title in 1977-78 then "
            "won back-to-back European Cups in 1979 and 1980 under Brian Clough — one of "
            "the greatest underdog stories in football history."
        ),
    ),
]

# ===========================================================
# Feature column name lists (5 dimensions)
# ===========================================================
# These names must match the column headers produced by
# the feature engineering modules in src/features/.

FEATURE_COLS: dict[str, list[str]] = {

    # ----------------------------------------------------------
    # Structural: squad resources relative to the competition
    # ----------------------------------------------------------
    "structural": [
        "squad_market_value_eur",          # total squad value (EUR)
        "squad_value_vs_league_avg",        # ratio: team value / league median
        "wage_bill_percentile",             # 0-100 within league
        "transfer_spend_net_eur",           # net transfer spend (EUR)
        "squad_size",                       # total registered players
    ],

    # ----------------------------------------------------------
    # Tactical: style, shape, and on-pitch execution
    # ----------------------------------------------------------
    "tactical": [
        "ppda",                             # passes allowed per defensive action
        "high_press_pct",                   # % of pressures applied in opp. half
        "xg_per90",                         # expected goals per 90 min
        "xga_per90",                        # expected goals against per 90 min
        "xg_overperformance",               # actual goals − xG (finishing efficiency)
        "possession_pct",                   # average % ball possession
        "formation_consistency_score",      # 0-1: how often the same shape is used
        "shots_on_target_pct",              # shots on target / total shots
        "goals_from_set_pieces_pct",        # % goals from corners/free-kicks
    ],

    # ----------------------------------------------------------
    # Leadership: managerial & captaincy stability
    # ----------------------------------------------------------
    "leadership": [
        "manager_tenure_days",              # days manager in post at season start
        "manager_previous_title_count",     # major titles won before this campaign
        "captain_age",                      # captain's age (years)
        "captain_intl_caps",                # international caps of designated captain
        "coaching_staff_continuity_score",  # 0-1: proportion of unchanged coaching staff
        "manager_win_rate_prior_season",    # win % in previous full season
    ],

    # ----------------------------------------------------------
    # Cohesion: squad chemistry & collective identity
    # ----------------------------------------------------------
    "cohesion": [
        "avg_squad_age",                    # mean age of outfield squad
        "core_xi_continuity_pct",           # % of matches with same 11 starters
        "nationality_diversity_index",      # Simpson's diversity index (0-1)
        "avg_seasons_together",             # avg years players have played together
        "homegrown_player_pct",             # % players from club's own academy
        "squad_injury_days_lost",           # cumulative player injury days in season
    ],

    # ----------------------------------------------------------
    # Contextual: external environment & baseline expectations
    # ----------------------------------------------------------
    "contextual": [
        "pre_tournament_elo",               # team ELO rating before competition
        "pre_season_bookmaker_odds",        # implied probability of winning outright
        "media_article_volume_pre",         # article count in 30 days before start
        "sentiment_score_pre",              # avg media sentiment before competition
        "group_strength_avg_elo",           # avg ELO of group-stage opponents
        "fixture_difficulty_index",         # schedule difficulty 0-1
    ],
}

# All feature columns flattened (convenience for model pipelines)
ALL_FEATURE_COLS: list[str] = [
    col for cols in FEATURE_COLS.values() for col in cols
]

# ===========================================================
# Model hyperparameters
# ===========================================================

MODEL_PARAMS: dict[str, dict] = {

    # ----------------------------------------------------------
    # Clustering: underdog archetype discovery
    # ----------------------------------------------------------
    "clustering": {
        "kmeans": {
            "n_clusters": 4,        # tune via elbow / silhouette analysis
            "random_state": 42,
            "n_init": 20,
            "max_iter": 500,
        },
        "dbscan": {
            "eps": 0.5,
            "min_samples": 2,
        },
        "umap": {
            "n_components": 2,
            "n_neighbors": 5,
            "min_dist": 0.3,
            "random_state": 42,
        },
    },

    # ----------------------------------------------------------
    # Classification: predict "exceeded expectations" label
    # ----------------------------------------------------------
    "classification": {
        "xgboost": {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": 42,
        },
        "random_forest": {
            "n_estimators": 200,
            "max_depth": 5,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
        "cross_validation": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": 42,
        },
    },

    # ----------------------------------------------------------
    # NLP sentiment analysis
    # ----------------------------------------------------------
    "nlp": {
        "sentiment_model": "distilbert-base-uncased-finetuned-sst-2-english",
        "batch_size": 32,
        "max_length": 512,
        "sentiment_window_days_pre": 30,   # days before competition starts
        "sentiment_window_days_post": 14,  # days after elimination / final
    },

    # ----------------------------------------------------------
    # SHAP explainability
    # ----------------------------------------------------------
    "shap": {
        "n_background_samples": 100,
        "plot_max_display": 15,
    },
}

# ===========================================================
# Quick self-test
# ===========================================================

if __name__ == "__main__":
    print("=== Underdog Football — Config ===\n")
    print(f"Project root : {ROOT_DIR}")
    print(f"Data paths   : { {k: str(v) for k, v in PATHS.items()} }\n")

    print(f"Case studies ({len(CASE_STUDIES)}):")
    for cs in CASE_STUDIES:
        print(f"  • {cs.name:<25} | {cs.season:<7} | {cs.competition_type:<10} | {cs.league}")

    print(f"\nFeature dimensions:")
    total = 0
    for dim, cols in FEATURE_COLS.items():
        print(f"  {dim:<15} → {len(cols)} features")
        total += len(cols)
    print(f"\nTotal features : {total}")
    print(f"ALL_FEATURE_COLS length check: {len(ALL_FEATURE_COLS)} (should be {total})")
