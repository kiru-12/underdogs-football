"""
contextual.py — Build contextual features.

Contextual features capture the *external environment* around a team:
how much were they expected to fail (pre-tournament odds / ELO), how much
media attention did they receive, and how hard was their fixture schedule?

These features help the model distinguish genuine underdogs (low expectations,
hard draw) from teams that were "supposed" to do well.

Input dataframe expected columns
----------------------------------
  pre_tournament_elo          Team ELO rating at start of competition
  bookmaker_win_prob          Implied probability of outright win (0-1)
  article_count_pre           News articles in 30 days before competition
  sentiment_avg_pre           Mean sentiment score pre-competition (-1 to +1)
  group_opponents_elo         List of ELO ratings of group stage opponents
  fixture_elo_sequence        List of opponent ELO ratings in order played

Output columns (matching config.FEATURE_COLS["contextual"])
-----------------------------------------------------------
  pre_tournament_elo
  pre_season_bookmaker_odds
  media_article_volume_pre
  sentiment_score_pre
  group_strength_avg_elo
  fixture_difficulty_index
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ELO normalisation ceiling — used for fixture difficulty scaling
ELO_MAX = 2200.0
ELO_MIN = 1200.0


def build_contextual_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute contextual features for every row in *df*.

    Parameters
    ----------
    df:
        DataFrame containing raw contextual columns (see module docstring).

    Returns
    -------
    pd.DataFrame with contextual feature columns appended.
    """
    df = df.copy()

    # --- Pre-tournament ELO (pass through) ---
    if "pre_tournament_elo" in df.columns:
        df["pre_tournament_elo"] = pd.to_numeric(df["pre_tournament_elo"], errors="coerce")
        logger.info("Built pre_tournament_elo.")
    else:
        df["pre_tournament_elo"] = np.nan
        logger.warning("Missing 'pre_tournament_elo' — pre_tournament_elo = NaN.")

    # --- Bookmaker odds: convert implied prob to decimal odds ---
    # Stored as implied probability; we keep that form for the model.
    # Fallback: pre_season_odds (decimal) → implied probability via 1/odds.
    if "bookmaker_win_prob" in df.columns:
        df["pre_season_bookmaker_odds"] = pd.to_numeric(
            df["bookmaker_win_prob"], errors="coerce"
        )
        logger.info("Built pre_season_bookmaker_odds from bookmaker_win_prob.")
    elif "pre_season_odds" in df.columns:
        odds = pd.to_numeric(df["pre_season_odds"], errors="coerce")
        df["pre_season_bookmaker_odds"] = (1.0 / odds).where(odds > 0, other=np.nan)
        logger.info("Built pre_season_bookmaker_odds from pre_season_odds (1/odds proxy).")
    else:
        df["pre_season_bookmaker_odds"] = np.nan
        logger.warning(
            "Missing 'bookmaker_win_prob' and 'pre_season_odds' — "
            "pre_season_bookmaker_odds = NaN."
        )

    # --- Media attention volume ---
    if "article_count_pre" in df.columns:
        df["media_article_volume_pre"] = (
            pd.to_numeric(df["article_count_pre"], errors="coerce").fillna(0)
        )
        logger.info("Built media_article_volume_pre.")
    else:
        df["media_article_volume_pre"] = np.nan
        logger.warning("Missing 'article_count_pre' — media_article_volume_pre = NaN.")

    # --- Pre-competition media sentiment ---
    if "sentiment_avg_pre" in df.columns:
        df["sentiment_score_pre"] = pd.to_numeric(df["sentiment_avg_pre"], errors="coerce")
        logger.info("Built sentiment_score_pre.")
    else:
        df["sentiment_score_pre"] = np.nan
        logger.warning("Missing 'sentiment_avg_pre' — sentiment_score_pre = NaN.")

    # --- Group stage opponent strength ---
    if "group_opponents_elo" in df.columns:
        df["group_strength_avg_elo"] = df["group_opponents_elo"].apply(_average_elo)
        logger.info("Built group_strength_avg_elo.")
    else:
        df["group_strength_avg_elo"] = np.nan
        logger.warning("Missing 'group_opponents_elo' — group_strength_avg_elo = NaN.")

    # --- Fixture difficulty index (0-1, normalised) ---
    if "fixture_elo_sequence" in df.columns:
        df["fixture_difficulty_index"] = df["fixture_elo_sequence"].apply(
            lambda seq: _fixture_difficulty(seq, ELO_MIN, ELO_MAX)
        )
        logger.info("Built fixture_difficulty_index.")
    else:
        df["fixture_difficulty_index"] = np.nan
        logger.warning("Missing 'fixture_elo_sequence' — fixture_difficulty_index = NaN.")

    contextual_cols = [
        "pre_tournament_elo",
        "pre_season_bookmaker_odds",
        "media_article_volume_pre",
        "sentiment_score_pre",
        "group_strength_avg_elo",
        "fixture_difficulty_index",
    ]

    logger.info("Contextual features built for %d rows.", len(df))
    return df[contextual_cols + [c for c in df.columns if c not in contextual_cols]]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _average_elo(elos: Any) -> float:
    """Return mean ELO from a list. Returns NaN if empty or invalid."""
    if not elos or (isinstance(elos, float) and np.isnan(elos)):
        return np.nan
    try:
        return float(np.mean(list(elos)))
    except (TypeError, ValueError):
        return np.nan


def _fixture_difficulty(elo_sequence: Any, elo_min: float, elo_max: float) -> float:
    """Normalise average opponent ELO to a 0-1 difficulty index.

    Higher = harder fixture list relative to the theoretical ELO scale.
    """
    avg = _average_elo(elo_sequence)
    if np.isnan(avg):
        return np.nan
    return float(np.clip((avg - elo_min) / (elo_max - elo_min), 0.0, 1.0))
