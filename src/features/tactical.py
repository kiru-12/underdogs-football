"""
tactical.py — Build tactical features.

Tactical features capture *how* a team played: their pressing intensity,
expected goals efficiency, possession style, and set-piece reliance.

All features degrade gracefully: if a required input column is absent, the
output column is filled with NaN and a warning is logged.

Engineered features
-------------------
  xg_overperformance
      Actual goals scored minus xG.  Positive values indicate a team scored
      more than expected — either through exceptional finishing or a repeatable
      tactical edge in key moments (e.g. Leicester / Leverkusen late goals).

  xga_underperformance
      xGA minus actual goals conceded.  Positive = conceded fewer than expected
      → goalkeeper quality or organised defensive structure.

  shot_efficiency
      Goals / shots on target.  Measures clinical finishing quality.
      Even a low-resource team can punch above its weight with elite converters.

  defensive_solidity
      1 / (xGA per game).  A higher score means the team allowed fewer
      expected goals per match — the backbone of every major underdog success.

  press_intensity_score
      Normalised inverse of PPDA (0-1 scale, 1 = most intense pressing).
      Lower PPDA means fewer passes allowed before a defensive action.
      Capped at the 5th / 95th percentile before normalisation to reduce
      the impact of outlier seasons.

  set_piece_reliance
      Set-piece goals as a fraction of total goals.  Teams with limited
      open-play threat (e.g. Greece 2004, Iceland 2016) often compensate
      via dead-ball precision.
"""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_tactical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer tactical features from match/season statistics.

    Each feature is computed only when its required input columns are
    present.  Missing inputs produce NaN output with a logged warning.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.  May come from FBref parquet files, the manual
        case-study CSV, or a merged dataset.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with tactical feature columns appended.
        New columns (when data is available): ``xg_overperformance``,
        ``xga_underperformance``, ``shot_efficiency``,
        ``defensive_solidity``, ``press_intensity_score``,
        ``set_piece_reliance``.
    """
    df = df.copy()

    # ── xg_overperformance ────────────────────────────────────────────────
    # A team that scores more goals than its xG is either a great finisher
    # or has a key player who outperforms expected metrics under pressure.
    # Requires: goals_scored (or goals_for) + xg
    goals_col = _first_present(df, ("goals_scored", "goals_for"))
    if goals_col and "xg" in df.columns:
        goals = pd.to_numeric(df[goals_col], errors="coerce")
        xg = pd.to_numeric(df["xg"], errors="coerce")
        df["xg_overperformance"] = goals - xg
        logger.info("Built xg_overperformance.")
    else:
        df["xg_overperformance"] = np.nan
        logger.warning(
            "Missing goals or xg columns — xg_overperformance = NaN."
        )

    # ── xga_underperformance ──────────────────────────────────────────────
    # Positive = team conceded fewer goals than their xGA suggested.
    # Captures goalkeeper heroics (e.g. Bounou for Morocco) and
    # organised defensive structures (e.g. Greece 2004).
    # Requires: goals_conceded (or goals_against) + xga
    conceded_col = _first_present(df, ("goals_conceded", "goals_against"))
    if conceded_col and "xga" in df.columns:
        conceded = pd.to_numeric(df[conceded_col], errors="coerce")
        xga = pd.to_numeric(df["xga"], errors="coerce")
        df["xga_underperformance"] = xga - conceded
        logger.info("Built xga_underperformance.")
    else:
        df["xga_underperformance"] = np.nan
        logger.warning(
            "Missing goals_conceded or xga columns — xga_underperformance = NaN."
        )

    # ── shot_efficiency ───────────────────────────────────────────────────
    # Goals per shot on target — how clinical is the team?
    # A high ratio can compensate for low overall shot volume (counter-attacking
    # teams like Leicester often took fewer shots but converted more).
    # Requires: goals_scored/goals_for + shots_on_target
    if goals_col and "shots_on_target" in df.columns:
        goals = pd.to_numeric(df[goals_col], errors="coerce")
        sot = pd.to_numeric(df["shots_on_target"], errors="coerce")
        df["shot_efficiency"] = _safe_divide_series(goals, sot)
        logger.info("Built shot_efficiency.")
    else:
        df["shot_efficiency"] = np.nan
        logger.warning(
            "Missing goals or shots_on_target — shot_efficiency = NaN."
        )

    # ── defensive_solidity ───────────────────────────────────────────────
    # 1 / (xGA per game).  A higher score = fewer expected goals allowed
    # per match.  Underdogs that go deep in tournaments almost always have
    # elite defensive numbers (Morocco xGA/game at 2022 WC was remarkable).
    # Requires: xga + mp (matches played)
    mp_col = _first_present(df, ("mp", "matches_played"))
    if "xga" in df.columns and mp_col:
        xga = pd.to_numeric(df["xga"], errors="coerce")
        mp = pd.to_numeric(df[mp_col], errors="coerce")
        xga_per_game = _safe_divide_series(xga, mp)
        df["defensive_solidity"] = _safe_divide_series(
            pd.Series(1.0, index=df.index), xga_per_game
        )
        logger.info("Built defensive_solidity.")
    else:
        df["defensive_solidity"] = np.nan
        logger.warning(
            "Missing xga or mp — defensive_solidity = NaN."
        )

    # ── press_intensity_score ─────────────────────────────────────────────
    # Normalised pressing intensity (0 = passive, 1 = extreme press).
    # PPDA = passes allowed per defensive action; lower = more aggressive.
    # We invert so that higher score = higher intensity, then min-max
    # normalise across the dataset.
    # Requires: ppda  (computed in fbref_scraper or via ppda_att / ppda_def)
    if "ppda" in df.columns:
        ppda = pd.to_numeric(df["ppda"], errors="coerce")
        # Cap at 5th/95th percentile to reduce outlier distortion
        lo, hi = ppda.quantile(0.05), ppda.quantile(0.95)
        ppda_clipped = ppda.clip(lo, hi)
        # Invert: lower PPDA → higher pressing → higher score
        inv = hi - ppda_clipped   # high value when PPDA is low
        rng = hi - lo
        df["press_intensity_score"] = inv / rng if rng > 0 else np.nan
        logger.info("Built press_intensity_score.")
    else:
        df["press_intensity_score"] = np.nan
        logger.warning("Missing 'ppda' — press_intensity_score = NaN.")

    # ── set_piece_reliance ────────────────────────────────────────────────
    # Set-piece goals as a fraction of total goals.  Greece 2004 scored most
    # of their goals from corners/free-kicks; Iceland 2016 were similarly
    # reliant on set-pieces and long throws.
    # Requires: goals_set_pieces + goals_scored/goals_for
    sp_col = _first_present(df, ("goals_set_pieces", "goals_from_set_pieces"))
    if sp_col and goals_col:
        sp_goals = pd.to_numeric(df[sp_col], errors="coerce")
        total_goals = pd.to_numeric(df[goals_col], errors="coerce")
        df["set_piece_reliance"] = _safe_divide_series(sp_goals, total_goals)
        logger.info("Built set_piece_reliance.")
    else:
        df["set_piece_reliance"] = np.nan
        logger.warning(
            "Missing set-piece goal or total goal data — set_piece_reliance = NaN."
        )

    logger.info("Tactical features complete for %d rows.", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_divide_series(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division returning NaN on zero denominators."""
    return (numerator / denominator).where(denominator != 0, other=np.nan)


# Keep the module-level alias for backward compatibility with other callers
_safe_divide = _safe_divide_series


def _first_present(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Return the first column name from *candidates* that exists in *df*."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _formation_consistency(formations: object) -> float:
    """Return proportion of matches played in the single most-used formation.

    Parameters
    ----------
    formations:
        List of formation strings per match (e.g. ["4-4-2", "4-4-2", "4-3-3"]).
        If NaN or empty, returns NaN.
    """
    if not isinstance(formations, list) or len(formations) == 0:
        return np.nan
    counts: Counter[str] = Counter(formations)
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / len(formations)

