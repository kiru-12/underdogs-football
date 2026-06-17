"""
cohesion.py — Build squad cohesion and leadership features.

Cohesion features measure the degree to which a squad has developed
shared understanding, trust, and collective identity — traits that
sports psychology literature consistently links to upset victories.

All features degrade gracefully: if a required input column is absent,
the output column is filled with NaN and a warning is logged.

Engineered features
-------------------
  core_retention_score
      Percentage of players from the previous season who are still in the
      squad (0-100).  High retention builds tactical familiarity — a key
      pattern in underdogs like Leverkusen (stable squad for 18+ months).

  manager_stability_score
      log(manager_tenure_months + 1) normalised to 0-1 across the dataset.
      Longer-serving managers tend to embed a clear identity (Clough at
      Nottingham Forest, Rehhagel with Greece, Hiddink with South Korea).

  key_player_dependency
      Boolean flag indicating that one player dominates the team's output
      (e.g. Vardy for Leicester, Bounou for Morocco).  Derived heuristically:
      True when ``key_player_2`` is absent/null OR the team's top scorer
      accounts for > 35% of goals.

  tactical_flexibility
      Number of distinct formations used across the season.  A value of 1
      signals a rigid but disciplined system; higher values indicate an
      adaptable manager.  Derived from ``formations_list`` if available,
      otherwise from the ``dominant_formation`` single-value column.

  squad_nationality_diversity
      Shannon entropy of player nationalities.  Higher entropy = more
      internationally diverse.  Relevant for both domestic underdogs
      (e.g. Leicester's many nationalities) and tournament sides.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_cohesion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer cohesion and leadership features from squad data.

    Each feature is computed only when its required input columns are
    present.  Missing inputs produce NaN output with a logged warning.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.  May come from the manual case-study CSV,
        Transfermarkt parquet files, or the full scraped dataset.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with cohesion feature columns appended.
        New columns (when data is available): ``core_retention_score``,
        ``manager_stability_score``, ``key_player_dependency``,
        ``tactical_flexibility``, ``squad_nationality_diversity``.
    """
    df = df.copy()

    # ── core_retention_score ──────────────────────────────────────────────
    # High retention reduces the learning curve at the start of a campaign.
    # Requires: retained_players_pct (direct) OR (squad_size + new_signings)
    if "retained_players_pct" in df.columns:
        df["core_retention_score"] = pd.to_numeric(
            df["retained_players_pct"], errors="coerce"
        ).clip(0, 100)
        logger.info("Built core_retention_score from retained_players_pct.")
    elif all(c in df.columns for c in ("squad_size", "new_signings")):
        size = pd.to_numeric(df["squad_size"], errors="coerce")
        new = pd.to_numeric(df["new_signings"], errors="coerce")
        retained = size - new
        df["core_retention_score"] = (_safe_divide(retained, size) * 100).clip(0, 100)
        logger.info("Built core_retention_score from squad_size - new_signings.")
    else:
        df["core_retention_score"] = np.nan
        logger.warning(
            "Missing retention data ('retained_players_pct' or 'new_signings') "
            "— core_retention_score = NaN."
        )

    # ── manager_stability_score ───────────────────────────────────────────
    # log(months + 1) transforms the long tail of very long tenures (Clough
    # 48 months vs a caretaker at 1 month) into a more interpretable scale.
    # The result is then min-max normalised across the dataset to 0-1.
    if "manager_tenure_months" in df.columns:
        tenure = pd.to_numeric(df["manager_tenure_months"], errors="coerce").clip(lower=0)
        log_tenure = np.log1p(tenure)   # log(x + 1), safe for x = 0
        lo, hi = log_tenure.min(), log_tenure.max()
        if hi > lo:
            df["manager_stability_score"] = (log_tenure - lo) / (hi - lo)
        else:
            # All values identical (e.g. single-row dataset) — set to 1.0
            df["manager_stability_score"] = 1.0
        logger.info("Built manager_stability_score.")
    else:
        df["manager_stability_score"] = np.nan
        logger.warning(
            "Missing 'manager_tenure_months' — manager_stability_score = NaN."
        )

    # ── key_player_dependency ─────────────────────────────────────────────
    # True when the team's success is heavily dependent on a single player.
    # Heuristic rules (applied in priority order):
    #   1. If top_scorer_goal_share > 0.35 → True
    #   2. If key_player_2 is null/empty but key_player_1 exists → True
    #   3. Otherwise → False
    if "top_scorer_goal_share" in df.columns:
        share = pd.to_numeric(df["top_scorer_goal_share"], errors="coerce")
        df["key_player_dependency"] = share > 0.35
        logger.info("Built key_player_dependency from top_scorer_goal_share.")
    elif "key_player_1" in df.columns:
        kp1 = df["key_player_1"].fillna("").astype(str).str.strip()
        kp2 = df["key_player_2"].fillna("").astype(str).str.strip() \
            if "key_player_2" in df.columns else pd.Series("", index=df.index)
        # Dependent if key_player_1 exists but key_player_2 is empty
        df["key_player_dependency"] = (kp1 != "") & (kp2 == "")
        logger.info("Built key_player_dependency from key_player columns.")
    else:
        df["key_player_dependency"] = np.nan
        logger.warning(
            "Missing 'key_player_1' or 'top_scorer_goal_share' "
            "— key_player_dependency = NaN."
        )

    # ── tactical_flexibility ──────────────────────────────────────────────
    # Count of distinct formations used.  A value of 1 = rigid system.
    # Prefers formations_list (match-level list) over dominant_formation.
    if "formations_list" in df.columns:
        df["tactical_flexibility"] = df["formations_list"].apply(
            _count_unique_formations
        )
        logger.info("Built tactical_flexibility from formations_list.")
    elif "dominant_formation" in df.columns:
        # Only one formation recorded per team → flexibility = 1 if known, else NaN
        has_formation = df["dominant_formation"].notna() & (
            df["dominant_formation"].astype(str).str.strip() != ""
        )
        df["tactical_flexibility"] = has_formation.map({True: 1, False: np.nan})
        logger.info(
            "Built tactical_flexibility from dominant_formation (all = 1 — "
            "only dominant formation known)."
        )
    else:
        df["tactical_flexibility"] = np.nan
        logger.warning(
            "Missing formation data — tactical_flexibility = NaN."
        )

    # ── squad_nationality_diversity ───────────────────────────────────────
    # Shannon entropy H = -Σ p_i * log(p_i) where p_i is the proportion
    # of players from nationality i.  Higher = more diverse.
    if "player_nationalities" in df.columns:
        df["squad_nationality_diversity"] = df["player_nationalities"].apply(
            _shannon_entropy
        )
        logger.info("Built squad_nationality_diversity from player_nationalities.")
    elif "top_players_json" in df.columns:
        # Transfermarkt top-players list contains nationality for ~3 players
        # — too sparse for meaningful entropy, but used as a rough signal.
        df["squad_nationality_diversity"] = df["top_players_json"].apply(
            _shannon_entropy_from_top_players_json
        )
        logger.info(
            "Built squad_nationality_diversity from top_players_json (sparse)."
        )
    else:
        df["squad_nationality_diversity"] = np.nan
        logger.warning(
            "Missing nationality data — squad_nationality_diversity = NaN."
        )

    logger.info("Cohesion features complete for %d rows.", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division returning NaN on zero denominators."""
    return (numerator / denominator).where(denominator != 0, other=np.nan)


def _count_unique_formations(formations: Any) -> float:
    """Return the count of distinct formation strings in a list."""
    if isinstance(formations, list) and formations:
        return float(len(set(formations)))
    if isinstance(formations, str) and formations.strip():
        try:
            import json
            parsed = json.loads(formations)
            if isinstance(parsed, list):
                return float(len(set(parsed)))
        except (ValueError, TypeError):
            pass
    return np.nan


def _shannon_entropy(nationalities: Any) -> float:
    """Compute Shannon entropy of a nationality list/dict.

    Parameters
    ----------
    nationalities:
        List of nationality strings, or dict {player_id: nationality},
        or a JSON string representation of either.

    Returns
    -------
    float — Shannon entropy H ≥ 0.  Returns NaN if unparseable or empty.
    """
    if nationalities is None or (
        isinstance(nationalities, float) and np.isnan(nationalities)
    ):
        return np.nan

    # Coerce from JSON string if needed
    if isinstance(nationalities, str):
        try:
            import json
            nationalities = json.loads(nationalities)
        except (ValueError, TypeError):
            return np.nan

    if isinstance(nationalities, dict):
        nationalities = list(nationalities.values())

    if not isinstance(nationalities, list) or not nationalities:
        return np.nan

    counts = Counter(nat for nat in nationalities if nat is not None)
    n = sum(counts.values())
    if n == 0:
        return np.nan

    probs = [c / n for c in counts.values()]
    entropy = -sum(p * np.log(p) for p in probs if p > 0)
    return round(float(entropy), 4)


def _shannon_entropy_from_top_players_json(top_players_json: Any) -> float:
    """Compute Shannon entropy from the top_players_json column (sparse data)."""
    if top_players_json is None or (
        isinstance(top_players_json, float) and np.isnan(top_players_json)
    ):
        return np.nan
    try:
        import json
        players = json.loads(top_players_json) if isinstance(top_players_json, str) \
            else top_players_json
        nationalities = [p.get("nationality") for p in players if isinstance(p, dict)]
        return _shannon_entropy(nationalities)
    except Exception:
        return np.nan


# ── Legacy helpers kept for backward compatibility ────────────────────────────

def _average_age(roster: Any) -> float:
    if not isinstance(roster, dict) or not roster:
        return np.nan
    ages = [p["age"] for p in roster.values() if "age" in p]
    return float(np.mean(ages)) if ages else np.nan


def _avg_seasons_at_club(roster: Any) -> float:
    if not isinstance(roster, dict) or not roster:
        return np.nan
    seasons = [p["seasons_at_club"] for p in roster.values() if "seasons_at_club" in p]
    return float(np.mean(seasons)) if seasons else np.nan


def _core_xi_continuity(starting_xis: Any) -> float:
    if not starting_xis or (isinstance(starting_xis, float) and np.isnan(starting_xis)):
        return np.nan
    counts = Counter(map(frozenset, starting_xis))
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / len(starting_xis)


def _simpsons_diversity_index(nationalities: Any) -> float:
    if not nationalities or (isinstance(nationalities, float) and np.isnan(nationalities)):
        return np.nan
    if isinstance(nationalities, dict):
        nationalities = list(nationalities.values())
    counts = Counter(nationalities)
    n = sum(counts.values())
    if n <= 1:
        return 0.0
    d = sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))
    return round(1 - d, 4)

