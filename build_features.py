"""
build_features.py — Master feature engineering pipeline.

Pipeline
--------
  1. Load data/raw/manual_case_studies.csv
  2. Load any scraped FBref / Transfermarkt parquet files from data/raw/
     and merge them into the base DataFrame where possible
  3. Call build_structural_features() → build_tactical_features()
     → build_cohesion_features() in sequence
  4. Identify numeric feature columns and apply MinMaxScaler (0-1)
  5. Save the final feature matrix to data/processed/features.csv
  6. Print a summary: shape, all feature columns, missing values per column

Run
---
    python build_features.py

Output
------
    data/processed/features.csv
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import PATHS
from src.features.structural import build_structural_features
from src.features.tactical import build_tactical_features
from src.features.cohesion import build_cohesion_features
from src.features.leadership import build_leadership_features
from src.features.contextual import build_contextual_features

# Configure logging so feature-builder warnings are visible in the terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s — %(message)s",
)
logger = logging.getLogger("build_features")

# ─────────────────────────────────────────────────────────────────────────────
# Column names that identify a row (not to be scaled)
# ─────────────────────────────────────────────────────────────────────────────
ID_COLS = {
    "team", "team_name", "season", "competition", "league",
    "league_or_tournament", "final_achievement",
    "manager_name", "dominant_formation", "playing_style",
    "key_player_1", "key_player_2",
    "rival_top_team_underperformed", "historic_first_time",
    "underdog_label", "case_study",
}

# Feature columns produced by the three feature builders (used to select
# what gets normalised)
FEATURE_COLS = [
    # Structural
    "squad_value_vs_league_avg",
    "wage_bill_percentile",
    "squad_depth_score",
    "youth_ratio",
    "foreign_player_ratio",
    # Tactical
    "xg_overperformance",
    "xga_underperformance",
    "shot_efficiency",
    "defensive_solidity",
    "press_intensity_score",
    "set_piece_reliance",
    # Cohesion
    "core_retention_score",
    "manager_stability_score",
    "key_player_dependency",
    "tactical_flexibility",
    "squad_nationality_diversity",
    # Leadership
    "manager_tenure_days",
    "manager_previous_title_count",
    "captain_age",
    "captain_intl_caps",
    "coaching_staff_continuity_score",
    "manager_win_rate_prior_season",
    # Contextual
    "pre_tournament_elo",
    "pre_season_bookmaker_odds",
    "media_article_volume_pre",
    "sentiment_score_pre",
    "group_strength_avg_elo",
    "fixture_difficulty_index",
]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_manual_case_studies() -> pd.DataFrame:
    """Load the manually curated case studies CSV.

    Returns
    -------
    pd.DataFrame — one row per case study.

    Raises
    ------
    FileNotFoundError if data/raw/manual_case_studies.csv does not exist.
    Run build_manual_case_studies.py first.
    """
    path = PATHS["raw"] / "manual_case_studies.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found.  Run 'python build_manual_case_studies.py' first."
        )
    df = pd.read_csv(path)
    logger.info("Loaded manual case studies: %d rows from %s", len(df), path.name)
    return df


def load_scraped_parquets(raw_dir: Path) -> pd.DataFrame | None:
    """Load and concatenate all parquet files from raw_dir/fbref/ and
    raw_dir/transfermarkt/.

    Only loads files that look like processed team-season stats (i.e. the
    filename matches the pattern ``{team}_{season}.parquet`` in the fbref
    subdirectory, or ``{team}_{year}_squad_value.parquet`` in the
    transfermarkt subdirectory).

    Returns
    -------
    pd.DataFrame or None if no parquet files are found.
    """
    frames: list[pd.DataFrame] = []

    for subdir in ("fbref", "transfermarkt"):
        sub_path = raw_dir / subdir
        if not sub_path.exists():
            continue
        for parquet in sorted(sub_path.glob("*.parquet")):
            try:
                frame = pd.read_parquet(parquet)
                frame["_source_file"] = parquet.name
                frames.append(frame)
                logger.info("Loaded scraped data: %s (%d rows)", parquet.name, len(frame))
            except Exception as exc:
                logger.warning("Could not load %s: %s", parquet.name, exc)

    if not frames:
        logger.info("No scraped parquet files found — using manual data only.")
        return None

    return pd.concat(frames, ignore_index=True)


def merge_scraped_into_manual(
    manual_df: pd.DataFrame,
    scraped_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Merge scraped stats columns into the manual case studies DataFrame.

    Matching is done on (team_name, season).  Only columns that don't already
    exist in *manual_df* are brought across from *scraped_df*.

    Parameters
    ----------
    manual_df:
        Base DataFrame from the manual CSV.
    scraped_df:
        Concatenated scraped parquet data, or None.

    Returns
    -------
    pd.DataFrame — enriched manual DataFrame.
    """
    if scraped_df is None:
        return manual_df

    # Normalise the team-name and season join keys
    manual_df = manual_df.copy()
    scraped_df = scraped_df.copy()

    scraped_key_col = "team_name" if "team_name" in scraped_df.columns else "team"
    manual_key_col  = "team"

    manual_df["_join_key"] = (
        manual_df[manual_key_col].str.strip().str.lower()
        + "|"
        + manual_df["season"].astype(str).str.strip()
    )
    scraped_df["_join_key"] = (
        scraped_df[scraped_key_col].str.strip().str.lower()
        + "|"
        + scraped_df["season"].astype(str).str.strip()
    )

    # Drop columns that already exist in manual_df to avoid _x/_y suffixes
    existing_cols = set(manual_df.columns) | {"_join_key"}
    new_cols = [c for c in scraped_df.columns if c not in existing_cols]
    scraped_slim = scraped_df[["_join_key"] + new_cols]

    merged = manual_df.merge(scraped_slim, on="_join_key", how="left")
    merged = merged.drop(columns=["_join_key"])
    logger.info(
        "Merged scraped data: %d new columns added.", len(new_cols)
    )
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalise_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Apply MinMaxScaler to numeric feature columns in-place.

    Only columns that are present in *df* AND have at least two distinct
    non-null values are scaled.  Boolean columns (like key_player_dependency)
    are converted to int (0/1) but not rescaled.

    Parameters
    ----------
    df:
        Feature DataFrame.
    feature_cols:
        List of column names to normalise.

    Returns
    -------
    pd.DataFrame — copy with normalised feature columns.
    """
    df = df.copy()
    scaler = MinMaxScaler()

    # Separate boolean-type columns from continuous numeric columns
    bool_cols: list[str] = []
    numeric_cols: list[str] = []

    for col in feature_cols:
        if col not in df.columns:
            continue
        if df[col].dtype == bool or df[col].dtype == object:
            bool_cols.append(col)
        else:
            numeric_cols.append(col)

    # Convert booleans to 0/1 int
    for col in bool_cols:
        df[col] = df[col].map({True: 1, False: 0, 1: 1, 0: 0}).astype("Int64")

    # Scale continuous columns that have enough variance
    scalable = [
        c for c in numeric_cols
        if df[c].notna().sum() >= 2 and df[c].nunique(dropna=True) > 1
    ]
    if scalable:
        # Only fit/transform on rows where ALL scalable columns are non-null
        # For rows with NaNs, MinMaxScaler would fail — use a masked approach
        for col in scalable:
            col_data = pd.to_numeric(df[col], errors="coerce")
            valid_mask = col_data.notna()
            if valid_mask.sum() < 2:
                continue
            col_min = col_data[valid_mask].min()
            col_max = col_data[valid_mask].max()
            if col_max > col_min:
                df.loc[valid_mask, col] = (
                    (col_data[valid_mask] - col_min) / (col_max - col_min)
                )
            else:
                df.loc[valid_mask, col] = 0.0  # all same value → 0
        logger.info("Normalised %d numeric feature columns.", len(scalable))

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Summary printing
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Print a detailed summary of the final feature matrix."""
    present = [c for c in feature_cols if c in df.columns]
    absent  = [c for c in feature_cols if c not in df.columns]

    print()
    print("=" * 65)
    print("FEATURE MATRIX — SUMMARY")
    print("=" * 65)
    print(f"  Shape            : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Feature columns  : {len(present)} present / {len(absent)} absent")
    print()

    print("  Feature columns (present):")
    for col in present:
        n_missing = df[col].isna().sum()
        pct = n_missing / len(df) * 100
        flag = "  ← HIGH RISK" if pct > 20 else ""
        print(f"    {col:<40} missing: {n_missing}/{len(df)} ({pct:.0f}%){flag}")

    if absent:
        print()
        print("  Feature columns not built (missing input data):")
        for col in absent:
            print(f"    {col}")

    total_missing = df[present].isna().sum().sum()
    total_cells = len(df) * len(present)
    print()
    print(f"  Total missing cells in feature matrix: {total_missing}/{total_cells} "
          f"({total_missing/total_cells:.1%})")
    print("=" * 65)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_features() -> pd.DataFrame:
    """Run the full feature engineering pipeline.

    Returns
    -------
    pd.DataFrame — the final normalised feature matrix.
    """
    # ── Step 1: Load base data ────────────────────────────────────────────
    df = load_manual_case_studies()
    scraped = load_scraped_parquets(PATHS["raw"])
    df = merge_scraped_into_manual(df, scraped)

    logger.info(
        "Input DataFrame: %d rows × %d columns", df.shape[0], df.shape[1]
    )

    # ── Step 2: Feature engineering pipeline ─────────────────────────────
    # Each function operates on whatever columns are present; missing inputs
    # produce NaN features with a logged warning.
    logger.info("--- Structural features ---")
    df = build_structural_features(df)

    logger.info("--- Tactical features ---")
    df = build_tactical_features(df)

    logger.info("--- Cohesion features ---")
    df = build_cohesion_features(df)

    logger.info("--- Leadership features ---")
    df = build_leadership_features(df)

    logger.info("--- Contextual features ---")
    df = build_contextual_features(df)

    # ── Step 3: Normalise numeric features ───────────────────────────────
    logger.info("--- Normalising feature columns ---")
    present_features = [c for c in FEATURE_COLS if c in df.columns]
    df = normalise_features(df, present_features)

    # ── Step 4: Save ─────────────────────────────────────────────────────
    PATHS["processed"].mkdir(parents=True, exist_ok=True)
    output_path = PATHS["processed"] / "features.csv"
    df.to_csv(output_path, index=False)
    logger.info("Saved feature matrix to %s", output_path)

    # ── Step 5: Print summary ─────────────────────────────────────────────
    print_summary(df, FEATURE_COLS)
    print(f"Saved: {output_path}")

    return df


if __name__ == "__main__":
    build_features()
