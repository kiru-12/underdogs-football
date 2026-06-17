"""
sentiment_features.py — Merge pre-season media sentiment into the feature matrix.

Engineered features
-------------------
  media_sentiment_score
      Mean VADER compound score across all pre-season articles for the team
      (range -1 to +1).  Teams with 0 articles are filled with the dataset
      mean so the column remains fully populated.

  low_expectation_score
      1 − MinMax-normalised(media_sentiment_score).
      Inverts the sentiment signal so that teams with very low or negative
      pre-season coverage (e.g. Greece 2004, Iceland 2016) receive a HIGH
      score — capturing the "nobody believed in us" underdog dynamic.
      Range: 0 (most hyped) → 1 (most doubted / ignored).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def merge_sentiment_features(
    features_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge pre-season sentiment scores into the main feature matrix.

    Parameters
    ----------
    features_df : pd.DataFrame
        Master feature matrix.  Must contain ``team`` and ``season`` columns.
    sentiment_df : pd.DataFrame
        Output of ``sentiment_scraper.py``.  Must contain ``team``,
        ``season``, and ``media_sentiment_score`` columns.

    Returns
    -------
    pd.DataFrame
        Copy of *features_df* with two new columns appended:
        ``media_sentiment_score`` and ``low_expectation_score``.

    Raises
    ------
    ValueError
        If ``team`` or ``season`` is missing from either DataFrame.
    """
    # ── Validate required columns ─────────────────────────────────────────
    for label, df, required in (
        ("features_df",  features_df,  ["team", "season"]),
        ("sentiment_df", sentiment_df, ["team", "season", "media_sentiment_score"]),
    ):
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"{label} is missing required column(s): {missing}"
            )

    features_df  = features_df.copy()
    sentiment_df = sentiment_df[["team", "season", "media_sentiment_score"]].copy()

    # ── Left-merge so all feature rows are preserved ──────────────────────
    merged = features_df.merge(
        sentiment_df,
        on=["team", "season"],
        how="left",
        suffixes=("", "_sentiment"),
    )

    # ── Identify teams that had no sentiment data ─────────────────────────
    missing_mask = merged["media_sentiment_score"].isna()
    if missing_mask.any():
        missing_teams = (
            merged.loc[missing_mask, ["team", "season"]]
            .apply(lambda r: f"{r['team']} ({r['season']})", axis=1)
            .tolist()
        )
        logger.warning(
            "No sentiment data for %d team(s) — filling with dataset mean: %s",
            len(missing_teams),
            ", ".join(missing_teams),
        )

    # ── Fill missing sentiment with the dataset mean ──────────────────────
    # Use the mean of available (non-null) values from sentiment_df so the
    # imputed value reflects real collected data, not the post-merge mean
    # which would also include already-imputed zeros.
    available_scores = pd.to_numeric(
        sentiment_df["media_sentiment_score"], errors="coerce"
    ).dropna()

    if available_scores.empty:
        logger.warning(
            "sentiment_df has no valid scores — filling media_sentiment_score with 0."
        )
        fill_value = 0.0
    else:
        fill_value = float(available_scores.mean())
        logger.info(
            "Sentiment fill value (dataset mean): %.4f  "
            "(computed over %d teams with data)",
            fill_value,
            len(available_scores),
        )

    merged["media_sentiment_score"] = (
        pd.to_numeric(merged["media_sentiment_score"], errors="coerce")
        .fillna(fill_value)
    )

    # ── low_expectation_score = 1 − MinMax(media_sentiment_score) ─────────
    # VADER compound ranges from -1 to +1 across the full dataset.
    # MinMax normalisation maps it to [0, 1] before inverting so that
    # 1 = most doubted / least expected to succeed.
    sentiment_col = merged["media_sentiment_score"]
    lo = sentiment_col.min()
    hi = sentiment_col.max()

    if hi > lo:
        normalised = (sentiment_col - lo) / (hi - lo)
    else:
        # All teams have identical sentiment — set to 0.5 (neutral)
        logger.warning(
            "All media_sentiment_score values are identical (%.4f). "
            "low_expectation_score set to 0.5 for all rows.",
            lo,
        )
        normalised = pd.Series(0.5, index=merged.index)

    merged["low_expectation_score"] = (1.0 - normalised).round(6)

    logger.info(
        "Sentiment merge complete.  "
        "media_sentiment_score range: [%.4f, %.4f]  |  "
        "low_expectation_score range: [%.4f, %.4f]",
        merged["media_sentiment_score"].min(),
        merged["media_sentiment_score"].max(),
        merged["low_expectation_score"].min(),
        merged["low_expectation_score"].max(),
    )

    return merged
