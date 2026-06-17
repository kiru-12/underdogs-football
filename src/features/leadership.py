"""
leadership.py — Build leadership features.

Leadership features proxy the stability, experience, and continuity of
the managerial and captaincy structures around a squad. A key hypothesis
is that underdog success correlates with longer-serving managers who have
built a clear team identity over multiple seasons.

Input dataframe expected columns
----------------------------------
  manager_appointed_date      Date manager took charge (datetime)
  season_start_date           Date the relevant season/tournament began (datetime)
  manager_titles_before       Major trophies won by manager before this campaign
  captain_birth_date          Captain's date of birth (datetime)
  captain_intl_caps           International appearances of the captain
  coaching_staff_ids_prev     Set of coaching staff IDs from prior season
  coaching_staff_ids_curr     Set of coaching staff IDs in current season
  manager_wins_prev           Wins in previous full season
  manager_mp_prev             Matches played in previous full season

Output columns (matching config.FEATURE_COLS["leadership"])
-----------------------------------------------------------
  manager_tenure_days
  manager_previous_title_count
  captain_age
  captain_intl_caps
  coaching_staff_continuity_score
  manager_win_rate_prior_season
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_leadership_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leadership features for every row in *df*.

    Parameters
    ----------
    df:
        DataFrame containing raw leadership-related columns (see module docstring).

    Returns
    -------
    pd.DataFrame with leadership feature columns appended.
    """
    df = df.copy()

    # --- Manager tenure at start of season (days) ---
    if "season_start_date" in df.columns and "manager_appointed_date" in df.columns:
        df["manager_tenure_days"] = (
            pd.to_datetime(df["season_start_date"])
            - pd.to_datetime(df["manager_appointed_date"])
        ).dt.days
        logger.info("Built manager_tenure_days from appointment dates.")
    elif "manager_tenure_months" in df.columns:
        df["manager_tenure_days"] = (
            pd.to_numeric(df["manager_tenure_months"], errors="coerce") * 30.44
        )
        logger.info("Built manager_tenure_days from manager_tenure_months (proxy).")
    else:
        df["manager_tenure_days"] = np.nan
        logger.warning(
            "Missing 'season_start_date'/'manager_appointed_date' and "
            "'manager_tenure_months' — manager_tenure_days = NaN."
        )

    # --- Previous title count (pass through with rename) ---
    if "manager_titles_before" in df.columns:
        df["manager_previous_title_count"] = df["manager_titles_before"].fillna(0)
        logger.info("Built manager_previous_title_count.")
    else:
        df["manager_previous_title_count"] = np.nan
        logger.warning("Missing 'manager_titles_before' — manager_previous_title_count = NaN.")

    # --- Captain age at start of season ---
    if "season_start_date" in df.columns and "captain_birth_date" in df.columns:
        df["captain_age"] = (
            pd.to_datetime(df["season_start_date"])
            - pd.to_datetime(df["captain_birth_date"])
        ).dt.days / 365.25
        logger.info("Built captain_age.")
    else:
        df["captain_age"] = np.nan
        logger.warning(
            "Missing 'season_start_date' or 'captain_birth_date' — captain_age = NaN."
        )

    # --- Captain international caps (pass through) ---
    if "captain_intl_caps" in df.columns:
        df["captain_intl_caps"] = pd.to_numeric(df["captain_intl_caps"], errors="coerce")
        logger.info("Built captain_intl_caps.")
    else:
        df["captain_intl_caps"] = np.nan
        logger.warning("Missing 'captain_intl_caps' — captain_intl_caps = NaN.")

    # --- Coaching staff continuity: Jaccard similarity between prev & curr staff ---
    df["coaching_staff_continuity_score"] = df.apply(
        lambda row: _jaccard_similarity(
            row.get("coaching_staff_ids_prev", set()),
            row.get("coaching_staff_ids_curr", set()),
        ),
        axis=1,
    )

    # --- Manager win rate in prior season ---
    if "manager_wins_prev" in df.columns and "manager_mp_prev" in df.columns:
        df["manager_win_rate_prior_season"] = _safe_divide(
            pd.to_numeric(df["manager_wins_prev"], errors="coerce"),
            pd.to_numeric(df["manager_mp_prev"], errors="coerce"),
        )
        logger.info("Built manager_win_rate_prior_season.")
    else:
        df["manager_win_rate_prior_season"] = np.nan
        logger.warning(
            "Missing 'manager_wins_prev' or 'manager_mp_prev' — "
            "manager_win_rate_prior_season = NaN."
        )

    leadership_cols = [
        "manager_tenure_days",
        "manager_previous_title_count",
        "captain_age",
        "captain_intl_caps",
        "coaching_staff_continuity_score",
        "manager_win_rate_prior_season",
    ]

    logger.info("Leadership features built for %d rows.", len(df))
    return df[leadership_cols + [c for c in df.columns if c not in leadership_cols]]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _jaccard_similarity(set_a, set_b) -> float:
    """Jaccard index between two sets. Returns NaN if both are empty."""
    if not set_a and not set_b:
        return np.nan
    if isinstance(set_a, float) or isinstance(set_b, float):
        return np.nan  # NaN sentinel
    intersection = len(set(set_a) & set(set_b))
    union = len(set(set_a) | set(set_b))
    return intersection / union if union > 0 else np.nan


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator).where(denominator != 0, other=np.nan)
