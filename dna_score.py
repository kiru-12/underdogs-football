"""
dna_score.py ?" Compute the Underdog DNA Score for each case study.
The Underdog DNA Score is a weighted composite index (0?"100) that quantifies
how strongly each team exhibits the characteristics of a successful underdog.
Score components & weights
--------------------------
  Component                   Weight  Primary feature mapping
  --------------------------  ------  -------------------------------------------------------
  tactical_clarity_score       0.20   press_intensity_score  *' fallback: tactical_flexibility
  clinical_efficiency_score    0.20   shot_efficiency        *' fallback: squad_value_vs_league_avg (inverted)
  cohesion_retention_score     0.15   core_retention_score   *' fallback: manager_stability_score
  leadership_quality_score     0.15   manager_stability_score
  contextual_opportunity_score 0.15   1 - squad_value_vs_league_avg (bigger underdog = higher score)
  motivation_culture_score     0.15   key_player_dependency  *' fallback: tactical_flexibility
Logic for missing values
------------------------
Each component is computed from its primary feature if present and non-null;
otherwise the fallback column is used.  If both are unavailable, the component
contributes 0 (neutral) to the total score with a logged warning.  The weights
of available components are re-normalised to sum to 1 so that partial scores
remain interpretable.
Run
---
    python dna_score.py
Outputs
-------
    data/processed/dna_scores.csv
"""

from __future__ import annotations
import io
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
# Ensure stdout handles Unicode on Windows CP1252 terminals

if sys.stdout.encoding and sys.stdout.encoding.upper() not in ("UTF-8", "UTF8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from config import PATHS
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s -- %(message)s")
logger = logging.getLogger("dna_score")

# Paths
FEATURES_CSV = PATHS["processed"] / "features.csv"
DNA_CSV      = PATHS["processed"] / "dna_scores.csv"

# Weight table
# Weights are grounded in the sports-science literature on upset victories:
#
#   Leadership / Cohesion   ?" most replicated predictor across studies
#                             (Clough 1979, Rehhagel 2004, Hiddink 2002)
#   Contextual opportunity  ?" pre-season odds capture *how much* of an underdog
#                             they truly were; highest single-feature signal
#   Tactical clarity        ?" organisational clarity distinguishes upsets from luck
#   Clinical efficiency     ?" finishing above xG is repeatable over a tournament
#   Motivation / culture    ?" star dependency + manager tenure (galvanising effect)
#
# (component_name, weight, primary_column, fallback_column, invert_primary)
# invert = True means higher raw value *' *lower* DNA component score

COMPONENTS: list[tuple[str, float, str, str | None, bool]] = [
    (
        "tactical_clarity_score",
        0.18,
        "press_intensity_score",   # 0-1, higher = more intense press
        "tactical_flexibility",    # number of formations (normalised)
        False,
    ),
    (
        "clinical_efficiency_score",
        0.15,
        "shot_efficiency",         # goals / shots on target (0-1 after scaling)
        "squad_value_vs_league_avg",  # inverted: low resources *' clinical efficiency needed
        False,                     # fallback is inverted (see logic below)
    ),
    (
        "cohesion_retention_score",
        0.20,
        "core_retention_score",    # 0-100 *' normalised 0-1
        "manager_stability_score", # 0-1, long tenure = cohesion proxy
        False,
    ),
    (
        "leadership_quality_score",
        0.20,
        "manager_stability_score", # 0-1
        None,
        False,
    ),
    (
        "contextual_opportunity_score",
        0.17,
        "pre_season_odds",         # higher odds = bigger underdog = more opportunity
        "squad_value_vs_league_avg",  # fallback: smaller squad value = more opportunity
        False,                     # odds: already higher = more underdog; no invert
    ),
    (
        "motivation_culture_score",
        0.10,
        "key_player_dependency",   # bool 0/1 ?" having a star = galvanising effect
        "manager_stability_score", # long-serving manager also motivates
        False,
    ),
]

def _safe_normalise(series: pd.Series) -> pd.Series:
    # Min-max normalise a Series to [0, 1], preserving NaN.
    # Always work on a float-typed copy so assignments of 0.5 / NaN are safe
    
    s = pd.to_numeric(series, errors="coerce").astype(float)
    lo, hi = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        # All same value *' 0.5 (neutral); all NaN *' NaN
        result = pd.Series(np.nan, index=s.index, dtype=float)
        if not pd.isna(lo):   # hi == lo: all-same non-null values
            result[s.notna()] = 0.5
        return result
    return (s - lo) / (hi - lo)
def _resolve_component(
    df: pd.DataFrame,
    component_name: str,
    primary_col: str,
    fallback_col: str | None,
    invert_primary: bool,
) -> pd.Series:
    """Return a 0-1 normalised Series for this DNA component.
    Primary column is used if present and has non-null data.
    The fallback is used when the primary is absent or all-null.
    For ``contextual_opportunity_score`` the primary (squad_value_vs_league_avg)
    is inverted so that smaller/weaker teams score higher.  The fallback
    (wage_bill_percentile) is also inverted for the same reason.
    """
    n = len(df)
    def _invert(s: pd.Series) -> pd.Series:
        lo, hi = s.min(skipna=True), s.max(skipna=True)
        if pd.isna(lo) or hi == lo:
            return s
        return hi - s + lo   # flip: max *' 0, min *' 1
    # Try primary
    if primary_col in df.columns and df[primary_col].notna().any():
        raw = pd.to_numeric(df[primary_col], errors="coerce")
        raw = _invert(raw) if invert_primary else raw
        normalised = _safe_normalise(raw)
        if normalised.notna().any():
            logger.info("  %s *? %s%s", component_name, primary_col,
                        " (inverted)" if invert_primary else "")
            return normalised
    # Try fallback
    if fallback_col and fallback_col in df.columns and df[fallback_col].notna().any():
        raw = pd.to_numeric(df[fallback_col], errors="coerce")
        # Contextual opportunity fallback (wage_bill_percentile) is also inverted
        if invert_primary and fallback_col in ("wage_bill_percentile",):
            raw = _invert(raw)
        normalised = _safe_normalise(raw)
        if normalised.notna().any():
            logger.info("  %s *? %s (fallback)", component_name, fallback_col)
            return normalised
    # Neither available
    logger.warning(
        "  %s: no usable data in '%s' or '%s' -- component = NaN",
        component_name, primary_col, fallback_col or "none",
    )
    return pd.Series(np.nan, index=df.index)
def calculate_dna_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the Underdog DNA Score for every row in *df*.
    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix (from data/processed/features.csv or any DataFrame
        with the expected feature columns).
    Returns
    -------
    pd.DataFrame
        Copy of *df* with two new columns:
        ``underdog_dna_score``  ?" composite index scaled to 0-100
        ``dna_rank``            ?" rank (1 = highest DNA score)
    """
    df = df.copy()
    logger.info("Computing Underdog DNA Score...")
    component_scores: dict[str, pd.Series] = {}
    component_weights: dict[str, float] = {}
    for (comp_name, weight, primary, fallback, invert) in COMPONENTS:
        score_series = _resolve_component(df, comp_name, primary, fallback, invert)
        component_scores[comp_name] = score_series
        component_weights[comp_name] = weight
    # Build a score matrix (n_teams ?-- n_components) for weighted aggregation
    score_df = pd.DataFrame(component_scores, index=df.index)
    # Re-normalise weights row-by-row over *available* components so that
    # missing components don't deflate teams disproportionately
    def _weighted_mean_row(row: pd.Series) -> float:
        valid_mask = row.notna()
        if not valid_mask.any():
            return np.nan
        valid_weights = pd.Series(
            {k: component_weights[k] for k in row.index[valid_mask]}
        )
        total_w = valid_weights.sum()
        if total_w == 0:
            return np.nan
        norm_weights = valid_weights / total_w
        return float((row[valid_mask] * norm_weights).sum())
    raw_scores = score_df.apply(_weighted_mean_row, axis=1)
    # Scale to 0-100
    lo, hi = raw_scores.min(skipna=True), raw_scores.max(skipna=True)
    if pd.notna(lo) and hi > lo:
        df["underdog_dna_score"] = ((raw_scores - lo) / (hi - lo) * 100).round(2)
    else:
        df["underdog_dna_score"] = (raw_scores * 100).round(2)
    # Rank (1 = highest DNA score)
    df["dna_rank"] = df["underdog_dna_score"].rank(ascending=False, method="min").astype("Int64")
    # Attach per-component columns for transparency
    for comp_name in component_scores:
        df[comp_name] = score_df[comp_name].round(4)
    logger.info("DNA Score computation complete.")
    return df
def print_leaderboard(df: pd.DataFrame) -> None:
    """Print a formatted leaderboard sorted by DNA rank."""
    id_cols = ["team", "season", "underdog_dna_score", "dna_rank"]
    if "competition" in df.columns:
        id_cols.insert(2, "competition")
    # Work on a copy sorted by rank; keep ALL columns so component lookup works
    sorted_df = df.sort_values("dna_rank").reset_index(drop=True)
    print()
    print("=" * 72)
    print("UNDERDOG DNA SCORE LEADERBOARD")
    print("=" * 72)
    header = f"  {'Rank':<6}{'Team':<26}{'Season':<10}"
    if "competition" in id_cols:
        header += f"{'Competition':<20}"
    header += f"{'DNA Score':>10}"
    print(header)
    print("-" * 72)
    for _, row in sorted_df.iterrows():
        line = f"  {str(row['dna_rank']):<6}{str(row['team']):<26}{str(row['season']):<10}"
        if "competition" in id_cols:
            line += f"{str(row['competition']):<20}"
        score_str = f"{row['underdog_dna_score']:.1f}" if pd.notna(row['underdog_dna_score']) else "N/A"
        line += f"{score_str:>10}"
        print(line)
    print("=" * 72)
    print()
    # Print component scores for full transparency
    comp_cols = [c[0] for c in COMPONENTS if c[0] in sorted_df.columns]
    if comp_cols:
        print("  Component scores (0 = low, 1 = high after normalisation):")
        print(f"  {'Team':<26}", end="")
        for c in comp_cols:
            short = c.replace("_score", "").replace("_", " ")[:14]
            print(f"  {short:>14}", end="")
        print()
        print("-" * (26 + 16 * len(comp_cols) + 2))
        for _, row in sorted_df.iterrows():
            print(f"  {str(row['team']):<26}", end="")
            for c in comp_cols:
                val = row.get(c, np.nan)
                print(f"  {f'{val:.2f}' if pd.notna(val) else 'N/A':>14}", end="")
            print()
        print()
def main() -> None:
    # "?"? Load data "?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"{FEATURES_CSV} not found.  Run 'python build_features.py' first."
        )
    df = pd.read_csv(FEATURES_CSV)
    print(f"Loaded features: {df.shape[0]} rows ?-- {df.shape[1]} columns")
    # "?"? Compute DNA scores "?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?
    df_scored = calculate_dna_score(df)
    # "?"? Print leaderboard "?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?
    print_leaderboard(df_scored)
    # "?"? Save "?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?"?
    PATHS["processed"].mkdir(parents=True, exist_ok=True)
    df_scored.to_csv(DNA_CSV, index=False)
    print(f"Saved DNA scores     -> {DNA_CSV}")
    print("\nDone.")
if __name__ == "__main__":
    main()
