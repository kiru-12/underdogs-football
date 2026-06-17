"""
build_manual_case_studies.py — Manually curated dataset for underdog case studies
that cannot be reliably scraped from automated sources (historical or international
tournaments with limited online data coverage).

Data sources consulted
----------------------
  - Wikipedia match records and tournament histories
  - Transfermarkt historical squad valuations
  - RSSSF (Rec.Sport.Soccer Statistics Foundation) archives
  - BBC Sport / Sky Sports historical records
  - Academic literature on sports upsets

Run
---
    python build_manual_case_studies.py

Output
------
    data/raw/manual_case_studies.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow imports from project root when run directly
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import PATHS

# ─────────────────────────────────────────────────────────────────────────────
# Field definitions
# ─────────────────────────────────────────────────────────────────────────────
#
#  team                          Team name
#  season                        Season identifier (e.g. "2015-16" or "2022")
#  competition                   Tournament or league full name
#  league_or_tournament          "league" | "tournament"
#  final_achievement             Plain-text description of the result
#  pre_season_odds               Decimal odds of winning outright before start
#                                (None where unavailable or N/A for tournaments
#                                 not offered by bookmakers at the time)
#  squad_market_value_eur        Estimated total squad value at season start (EUR)
#                                Source: Transfermarkt historical data
#  wage_bill_rank                Rank within competition by wage bill
#                                (1 = highest spender, None for international)
#  manager_name                  Manager's full name
#  manager_tenure_months         Months in charge at start of competition
#  dominant_formation            Most-used tactical shape (e.g. "4-4-2")
#  playing_style                 Short descriptor of team identity
#  key_player_1                  Most impactful player (full name)
#  key_player_2                  Second most impactful player (full name)
#  rival_top_team_underperformed Whether a pre-tournament favourite underperformed
#  historic_first_time           Whether the achievement was a historical first
#  underdog_label                Always True for this dataset (all are underdogs)

CASE_STUDIES: list[dict] = [

    # ── Leicester City 2015-16 ───────────────────────────────────────────────
    # 5000-1 pre-season favourites. Won Premier League by 10 points.
    # Squad cost ~£52m (rivals Chelsea/Man City spent 10× more).
    {
        "team":                          "Leicester City",
        "season":                        "2015-16",
        "competition":                   "English Premier League",
        "league_or_tournament":          "league",
        "final_achievement":             "Premier League champions — first title in club history",
        "pre_season_odds":               5000.0,   # 5000-1 outright odds
        "squad_market_value_eur":        76_200_000,
        "wage_bill_rank":                17,        # ~17th of 20 PL clubs
        "manager_name":                  "Claudio Ranieri",
        "manager_tenure_months":         10,        # appointed July 2015
        "dominant_formation":            "4-4-2",
        "playing_style":                 "defensive block, rapid counter-attack",
        "key_player_1":                  "Jamie Vardy",
        "key_player_2":                  "Riyad Mahrez",
        "rival_top_team_underperformed": True,      # Chelsea title defence collapsed
        "historic_first_time":           True,      # first ever PL title for Leicester
        "underdog_label":                True,
    },

    # ── Morocco 2022 FIFA World Cup ──────────────────────────────────────────
    # Eliminated Belgium (2nd in world), Spain, and Portugal. First African/Arab
    # nation to reach a World Cup semi-final. Manager appointed just 3 months prior.
    {
        "team":                          "Morocco",
        "season":                        "2022",
        "competition":                   "FIFA World Cup",
        "league_or_tournament":          "tournament",
        "final_achievement":             "Semi-final — first African and Arab nation to reach WC semis",
        "pre_season_odds":               150.0,    # ~150-1 to win tournament
        "squad_market_value_eur":        285_000_000,
        "wage_bill_rank":                None,      # international tournament
        "manager_name":                  "Walid Regragui",
        "manager_tenure_months":         3,         # appointed September 2022
        "dominant_formation":            "4-1-4-1",
        "playing_style":                 "low block, defensive solidity, set-piece threat",
        "key_player_1":                  "Yassine Bounou",
        "key_player_2":                  "Achraf Hakimi",
        "rival_top_team_underperformed": False,
        "historic_first_time":           True,
        "underdog_label":                True,
    },

    # ── Bayer Leverkusen 2023-24 ─────────────────────────────────────────────
    # First ever unbeaten Bundesliga season. Bayern had won 11 consecutive titles.
    # Leverkusen also reached the Europa League final and DFB-Pokal final.
    {
        "team":                          "Bayer Leverkusen",
        "season":                        "2023-24",
        "competition":                   "Bundesliga",
        "league_or_tournament":          "league",
        "final_achievement":             "Bundesliga champions — first title in club history; unbeaten all season",
        "pre_season_odds":               25.0,     # ~25-1 vs Bayern at ~1.25
        "squad_market_value_eur":        630_000_000,
        "wage_bill_rank":                3,         # 3rd in Bundesliga
        "manager_name":                  "Xabi Alonso",
        "manager_tenure_months":         18,        # appointed October 2022
        "dominant_formation":            "3-4-2-1",
        "playing_style":                 "high press, positional, late-goal mentality",
        "key_player_1":                  "Florian Wirtz",
        "key_player_2":                  "Granit Xhaka",
        "rival_top_team_underperformed": True,      # Bayern lost the title race
        "historic_first_time":           True,      # first unbeaten Bundesliga season ever
        "underdog_label":                True,
    },

    # ── Greece UEFA Euro 2004 ────────────────────────────────────────────────
    # 80-1 outsiders. Beat hosts Portugal in the final. Relied almost entirely on
    # players from the domestic Greek Super League.
    {
        "team":                          "Greece",
        "season":                        "2004",
        "competition":                   "UEFA European Championship",
        "league_or_tournament":          "tournament",
        "final_achievement":             "Euro 2004 champions — beat hosts Portugal in group stage AND final",
        "pre_season_odds":               80.0,
        "squad_market_value_eur":        38_000_000,  # estimated; mostly domestic players
        "wage_bill_rank":                None,
        "manager_name":                  "Otto Rehhagel",
        "manager_tenure_months":         36,           # appointed 2001
        "dominant_formation":            "4-5-1",
        "playing_style":                 "deep defensive block, set-piece goals, disciplined shape",
        "key_player_1":                  "Theodoros Zagorakis",
        "key_player_2":                  "Angelos Charisteas",
        "rival_top_team_underperformed": True,         # France (holders), Czech Republic
        "historic_first_time":           True,         # first major tournament win for Greece
        "underdog_label":                True,
    },

    # ── FC Porto UEFA Champions League 2003-04 ───────────────────────────────
    # Eliminated Manchester United (Mourinho's famous touchline run), Lyon, Monaco.
    # Valued far below rivals; squad budget was a fraction of England's top clubs.
    {
        "team":                          "FC Porto",
        "season":                        "2003-04",
        "competition":                   "UEFA Champions League",
        "league_or_tournament":          "tournament",
        "final_achievement":             "UEFA Champions League winners — eliminated Man Utd, Lyon, Monaco",
        "pre_season_odds":               100.0,
        "squad_market_value_eur":        72_000_000,
        "wage_bill_rank":                None,
        "manager_name":                  "José Mourinho",
        "manager_tenure_months":         24,    # appointed 2002
        "dominant_formation":            "4-3-3",
        "playing_style":                 "collective pressing, high organisation, ruthless in transition",
        "key_player_1":                  "Deco",
        "key_player_2":                  "Ricardo Carvalho",
        "rival_top_team_underperformed": False,
        "historic_first_time":           False,  # Porto had won UCL before (1987)
        "underdog_label":                True,
    },

    # ── Denmark UEFA Euro 1992 ───────────────────────────────────────────────
    # Called up 10 days before the tournament after Yugoslavia's disqualification.
    # Players were recalled from their summer holidays. Beat France and Germany.
    {
        "team":                          "Denmark",
        "season":                        "1992",
        "competition":                   "UEFA European Championship",
        "league_or_tournament":          "tournament",
        "final_achievement":             "Euro 1992 champions — late replacement, recalled from holidays",
        "pre_season_odds":               None,   # not widely offered as a replacement entry
        "squad_market_value_eur":        None,   # Transfermarkt data not available pre-2000
        "wage_bill_rank":                None,
        "manager_name":                  "Richard Møller Nielsen",
        "manager_tenure_months":         36,
        "dominant_formation":            "4-3-3",
        "playing_style":                 "organised, disciplined, direct when needed",
        "key_player_1":                  "Peter Schmeichel",
        "key_player_2":                  "Brian Laudrup",
        "rival_top_team_underperformed": True,   # Germany were pre-tournament favourites
        "historic_first_time":           False,
        "underdog_label":                True,
    },

    # ── Iceland UEFA Euro 2016 ───────────────────────────────────────────────
    # Population 336,000 — smallest nation ever to qualify. Eliminated England 2-1.
    # Co-managed by a part-time dentist and a full-time coach.
    {
        "team":                          "Iceland",
        "season":                        "2016",
        "competition":                   "UEFA European Championship",
        "league_or_tournament":          "tournament",
        "final_achievement":             "Quarter-final — eliminated England 2-1 in Round of 16",
        "pre_season_odds":               300.0,
        "squad_market_value_eur":        52_000_000,
        "wage_bill_rank":                None,
        "manager_name":                  "Lars Lagerbäck / Heimir Hallgrímsson",
        "manager_tenure_months":         24,
        "dominant_formation":            "4-4-2",
        "playing_style":                 "long throws, set-pieces, defensive resilience, aerial threat",
        "key_player_1":                  "Gylfi Sigurdsson",
        "key_player_2":                  "Aron Gunnarsson",
        "rival_top_team_underperformed": True,    # England failed to break them down
        "historic_first_time":           True,    # smallest nation to reach Euro QF
        "underdog_label":                True,
    },

    # ── South Korea FIFA World Cup 2002 ─────────────────────────────────────
    # Co-hosts. Eliminated Poland, Portugal, Italy (AET), Spain (on penalties).
    # First Asian nation to reach a semi-final. Hiddink transformed fitness levels.
    {
        "team":                          "South Korea",
        "season":                        "2002",
        "competition":                   "FIFA World Cup",
        "league_or_tournament":          "tournament",
        "final_achievement":             "Semi-final (4th place) — first Asian nation in WC semi-final",
        "pre_season_odds":               500.0,
        "squad_market_value_eur":        48_000_000,
        "wage_bill_rank":                None,
        "manager_name":                  "Guus Hiddink",
        "manager_tenure_months":         18,
        "dominant_formation":            "4-4-2",
        "playing_style":                 "high-intensity pressing, exceptional fitness, tactical flexibility",
        "key_player_1":                  "Park Ji-sung",
        "key_player_2":                  "Hong Myung-bo",
        "rival_top_team_underperformed": True,    # Portugal, Italy, Spain all eliminated
        "historic_first_time":           True,
        "underdog_label":                True,
    },

    # ── Nottingham Forest European Cup 1979 ─────────────────────────────────
    # Promoted from Division 2 just two years earlier. Won the European Cup in 1979
    # and defended it in 1980. Brian Clough's greatest achievement.
    {
        "team":                          "Nottingham Forest",
        "season":                        "1979",
        "competition":                   "European Cup (UEFA Champions League predecessor)",
        "league_or_tournament":          "tournament",
        "final_achievement":             "European Cup winners 1979 — second season in top flight after Div 2 promotion",
        "pre_season_odds":               None,   # pre-modern betting markets
        "squad_market_value_eur":        None,   # pre-Transfermarkt era
        "wage_bill_rank":                None,
        "manager_name":                  "Brian Clough",
        "manager_tenure_months":         48,
        "dominant_formation":            "4-4-2",
        "playing_style":                 "patient build-up, strong defensive shape, quick transitions",
        "key_player_1":                  "Peter Shilton",
        "key_player_2":                  "Trevor Francis",
        "rival_top_team_underperformed": False,
        "historic_first_time":           True,   # first promoted-club to win European Cup
        "underdog_label":                True,
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Build and save DataFrame
# ─────────────────────────────────────────────────────────────────────────────

def build_manual_case_studies() -> pd.DataFrame:
    """Build the manual case studies DataFrame and save to CSV.

    Returns
    -------
    pd.DataFrame — one row per case study.
    """
    df = pd.DataFrame(CASE_STUDIES)

    # Enforce dtypes where possible
    df["squad_market_value_eur"] = pd.to_numeric(
        df["squad_market_value_eur"], errors="coerce"
    )
    df["pre_season_odds"] = pd.to_numeric(df["pre_season_odds"], errors="coerce")
    df["manager_tenure_months"] = pd.to_numeric(
        df["manager_tenure_months"], errors="coerce"
    )
    df["wage_bill_rank"] = pd.to_numeric(df["wage_bill_rank"], errors="coerce")

    # Ensure output directory exists
    output_dir = PATHS["raw"]
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "manual_case_studies.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}\n")
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of the case studies DataFrame."""
    print("=" * 65)
    print("MANUAL CASE STUDIES — SUMMARY")
    print("=" * 65)
    print(f"Rows:     {len(df)}")
    print(f"Columns:  {len(df.columns)}")
    print()

    # Per-column missing value summary
    missing = df.isnull().sum()
    print("Missing values per column:")
    for col, n in missing.items():
        pct = n / len(df) * 100
        flag = " ⚠ HIGH RISK" if pct > 20 else ""
        if n > 0:
            print(f"  {col:<40} {n:>2}/{len(df)}  ({pct:5.1f}%){flag}")
    print()

    # League vs tournament split
    print("Competition type breakdown:")
    print(df["league_or_tournament"].value_counts().to_string())
    print()

    # Historic firsts
    n_historic = df["historic_first_time"].sum()
    print(f"Teams achieving a 'historic first': {n_historic}/{len(df)}")

    # Squad value range (exclude None)
    values = df["squad_market_value_eur"].dropna()
    if not values.empty:
        print(
            f"\nSquad market value range (EUR): "
            f"€{int(values.min()):,} – €{int(values.max()):,}"
        )
        print(f"Average squad value (available): €{int(values.mean()):,}")

    # Odds range
    odds = df["pre_season_odds"].dropna()
    if not odds.empty:
        print(f"\nPre-season odds range: {int(odds.min())}-1 to {int(odds.max())}-1")

    print()
    print("Team list:")
    for _, row in df.iterrows():
        odds_str = f"{int(row['pre_season_odds'])}-1" if pd.notna(row["pre_season_odds"]) else "N/A"
        print(f"  • {row['team']:<25} {row['season']:<8} odds: {odds_str}")

    print("=" * 65)


if __name__ == "__main__":
    df = build_manual_case_studies()
    print_summary(df)
