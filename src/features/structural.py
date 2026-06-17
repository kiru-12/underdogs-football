"""
structural.py — Build structural features.

Structural features capture how well-resourced a team was *relative to
the competition they competed in*.  The core idea is the "underdog ratio":
how much weaker were they financially compared to the average?

All features degrade gracefully: if a required input column is absent, the
output column is filled with NaN and a warning is logged.  This lets the
function run on both the manual case-study CSV and the full scraped dataset.

Engineered features
-------------------
  squad_value_vs_league_avg
      Ratio of this team's squad market value to the mean value across all
      teams in the same competition.  A value < 1 means the team is worth
      less than average — the classic underdog signal.

  wage_bill_percentile
      Wage-spending percentile within the competition (0 = lowest, 100 =
      highest spender).  Derived from ``wage_bill_rank`` if present, or from
      ``league_wage_bill_eur`` percentile scoring if the raw values exist.

  squad_depth_score
      Count of players whose individual market value exceeds 20% of the
      squad's average per-player value.  A higher score means a richer pool
      of "above-average" players — another structural advantage.

  youth_ratio
      Fraction of squad players aged 23 or under (0-1).  Younger squads
      often indicate a development-led club rather than a big-budget buyer.

  foreign_player_ratio
      Fraction of non-domestic players in the squad (0-1).  Underdog
      international tournament teams often have high homogrown ratios.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

logger = logging.getLogger(__name__)


def build_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer structural features from squad/financial data.

    Each feature is computed only when its required input columns are
    present.  Missing inputs produce NaN output with a logged warning rather
    than raising an exception.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.  May come from the manual case-study CSV, FBref
        parquet files, Transfermarkt parquet files, or a merge of all three.
        See module docstring for expected column names.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with structural feature columns appended.
        New columns: ``squad_value_vs_league_avg``, ``wage_bill_percentile``,
        ``squad_depth_score``, ``youth_ratio``, ``foreign_player_ratio``.
    """
    df = df.copy()

    # ── squad_value_vs_league_avg ─────────────────────────────────────────
    # Ratio of a team's total squad value to the mean across all teams in
    # the same competition.  Values < 1.0 signal the underdog.
    # Requires: squad_market_value_eur
    # Denominator priority:
    #   1. league_median_value_eur column (explicit league benchmark)
    #   2. within-dataset mean via _competition_mean (scraped multi-team data)
    if "squad_market_value_eur" in df.columns:
        values = pd.to_numeric(df["squad_market_value_eur"], errors="coerce")
        if "league_median_value_eur" in df.columns:
            league_mean = pd.to_numeric(df["league_median_value_eur"], errors="coerce")
        else:
            league_mean = _competition_mean(df, values)
        df["squad_value_vs_league_avg"] = _safe_divide(values, league_mean)
        logger.info("Built squad_value_vs_league_avg.")
    else:
        df["squad_value_vs_league_avg"] = np.nan
        logger.warning("Missing 'squad_market_value_eur' — squad_value_vs_league_avg = NaN.")

    # ── wage_bill_percentile ──────────────────────────────────────────────
    # Wage-spending rank converted to a 0-100 percentile.
    # Strategy A: raw wage values in league_wage_bill_eur → percentileofscore
    # Strategy B: wage_bill_rank (integer rank, lower = higher spender) → invert
    if "league_wage_bill_eur" in df.columns:
        vals = pd.to_numeric(df["league_wage_bill_eur"], errors="coerce")
        df["wage_bill_percentile"] = vals.apply(
            lambda v: percentileofscore(vals.dropna(), v, kind="rank")
            if pd.notna(v) else np.nan
        )
        logger.info("Built wage_bill_percentile from raw wage values.")
    elif "wage_bill_rank" in df.columns:
        rank = pd.to_numeric(df["wage_bill_rank"], errors="coerce")
        # Determine total number of teams in the competition
        n_teams = _competition_size(df, rank)
        # Invert: rank 1 (highest spender) → 100th percentile
        df["wage_bill_percentile"] = ((n_teams - rank + 1) / n_teams * 100).clip(0, 100)
        logger.info("Built wage_bill_percentile from wage_bill_rank.")
    else:
        df["wage_bill_percentile"] = np.nan
        logger.warning(
            "Missing both 'league_wage_bill_eur' and 'wage_bill_rank' — "
            "wage_bill_percentile = NaN."
        )

    # ── squad_depth_score ─────────────────────────────────────────────────
    # Count of players worth more than 20% of the average player value.
    # This requires per-player valuation data (stored as a JSON list).
    # Falls back to NaN when only aggregate squad value is available.
    if "player_values_json" in df.columns:
        df["squad_depth_score"] = df["player_values_json"].apply(_depth_score)
        logger.info("Built squad_depth_score from player_values_json.")
    elif all(c in df.columns for c in ("squad_market_value_eur", "squad_size")):
        # Rough proxy: squad depth is higher when total value is large but
        # squad is small (concentrated quality).  We cannot compute the true
        # count without per-player data, so we set NaN and warn.
        df["squad_depth_score"] = np.nan
        logger.warning(
            "No player-level value data ('player_values_json') — "
            "squad_depth_score = NaN."
        )
    else:
        df["squad_depth_score"] = np.nan
        logger.warning(
            "Insufficient data for squad_depth_score — set to NaN."
        )

    # ── youth_ratio ───────────────────────────────────────────────────────
    # Fraction of players aged ≤ 23.  Requires player-level age data.
    if "player_ages_json" in df.columns:
        df["youth_ratio"] = df["player_ages_json"].apply(_youth_ratio)
        logger.info("Built youth_ratio from player_ages_json.")
    else:
        df["youth_ratio"] = np.nan
        logger.warning(
            "No player-level age data ('player_ages_json') — youth_ratio = NaN."
        )

    # ── foreign_player_ratio ─────────────────────────────────────────────
    # Fraction of non-domestic players.  Derived from foreign_players /
    # squad_size when per-player nationality data is unavailable.
    if "player_nationalities" in df.columns:
        df["foreign_player_ratio"] = df["player_nationalities"].apply(
            _foreign_ratio_from_list
        )
        logger.info("Built foreign_player_ratio from player_nationalities.")
    elif all(c in df.columns for c in ("foreign_players", "squad_size")):
        foreign = pd.to_numeric(df["foreign_players"], errors="coerce")
        size = pd.to_numeric(df["squad_size"], errors="coerce")
        df["foreign_player_ratio"] = _safe_divide(foreign, size)
        logger.info("Built foreign_player_ratio from foreign_players / squad_size.")
    else:
        df["foreign_player_ratio"] = np.nan
        logger.warning(
            "Missing player nationality data — foreign_player_ratio = NaN."
        )

    logger.info("Structural features complete for %d rows.", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division that returns NaN instead of inf/zero-division."""
    return (numerator / denominator).where(denominator != 0, other=np.nan)


def _competition_mean(df: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Return per-row competition mean of *values*, grouped by competition column.

    Falls back to the global mean if no competition column is present.
    """
    for col in ("competition", "league", "competition_key"):
        if col in df.columns:
            return df.groupby(col)[values.name or 0].transform("mean").reindex(df.index)
    # No grouping column available — use global mean as the denominator
    mean_val = values.mean()
    return pd.Series(mean_val, index=df.index)


def _competition_size(df: pd.DataFrame, rank: pd.Series) -> pd.Series:
    """Return per-row competition size (number of teams) for rank inversion.

    Uses groupby count if a competition column is present, otherwise
    falls back to the global max rank observed in the dataset.
    """
    for col in ("competition", "league", "competition_key"):
        if col in df.columns:
            return df.groupby(col)[rank.name or 0].transform("max").reindex(df.index)
    return pd.Series(rank.max(), index=df.index)


def _depth_score(player_values_json) -> float:
    """Compute squad depth from a JSON list of player values (EUR).

    Returns the count of players whose value > 20% of the squad average.
    """
    import json as _json
    if player_values_json is None or (
        isinstance(player_values_json, float) and np.isnan(player_values_json)
    ):
        return np.nan
    try:
        values = _json.loads(player_values_json) if isinstance(player_values_json, str) \
            else list(player_values_json)
        values = [v for v in values if v is not None]
        if not values:
            return np.nan
        threshold = np.mean(values) * 0.20
        return float(sum(1 for v in values if v > threshold))
    except Exception:
        return np.nan


def _youth_ratio(player_ages_json) -> float:
    """Compute youth ratio (≤23 years old) from a JSON list of player ages."""
    import json as _json
    if player_ages_json is None or (
        isinstance(player_ages_json, float) and np.isnan(player_ages_json)
    ):
        return np.nan
    try:
        ages = _json.loads(player_ages_json) if isinstance(player_ages_json, str) \
            else list(player_ages_json)
        ages = [a for a in ages if a is not None]
        if not ages:
            return np.nan
        return float(sum(1 for a in ages if a <= 23) / len(ages))
    except Exception:
        return np.nan


def _foreign_ratio_from_list(player_nationalities) -> float:
    """Compute foreign ratio when a competition country column is absent.

    Without a reference domestic nationality we cannot determine 'foreign'
    from a list alone — returns NaN.  The two-column path
    (foreign_players / squad_size) is preferred.
    """
    return np.nan

