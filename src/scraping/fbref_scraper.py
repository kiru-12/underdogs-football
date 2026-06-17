"""
fbref_scraper.py — Collect team-season statistics from FBref.com.

Uses requests + BeautifulSoup exclusively (no Selenium, no soccerdata).

Stats collected
---------------
  possession_pct        Average % ball possession
  xg                    Season total expected goals (for)
  xga                   Season total expected goals against
  shots_total           Total shots attempted
  shots_on_target       Shots on target
  shots_on_target_pct   Shot accuracy (%)
  progressive_passes    Progressive passes (ball moved ≥10 yards toward goal)
  goals_scored          Actual goals scored
  goals_conceded        Actual goals conceded
  clean_sheets          Matches where the team kept a clean sheet
  clean_sheets_pct      Clean sheet rate (%)
  pressures             Total pressing actions (opponent pressed)
  pressures_att_third   Pressing actions in the attacking third (high press proxy)
  pressure_regains      Pressures that directly won the ball back
  ppda                  Passes Per Defensive Action (derived, see note below)
  mp / wins / draws / losses  Season record

PPDA derivation
---------------
PPDA = opponent_passes / (tackles + interceptions)

This is an approximation of the Opta/StatsBomb PPDA metric using FBref's
available data. A lower PPDA indicates a more aggressive pressing team.

Caching
-------
  Raw HTML is saved to   data/raw/fbref/html/<team>_<season>_<stat_type>.html
  Processed DataFrame is cached as data/raw/fbref/<team>_<season>.parquet

Usage
-----
    # Standalone function
    df = fetch_fbref_team_stats("Leicester City", "2015-16",
                                league_key="English Premier League")

    # Class-based (batch / cache management)
    scraper = FBrefScraper()
    df = scraper.get_season_stats("Leicester City",
                                  "English Premier League", "2015-16")
    all_df = scraper.get_all_case_studies()
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import CASE_STUDIES, PATHS

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Competition configuration
# Maps league_key (from config.py) → FBref competition ID + URL slug
# ─────────────────────────────────────────────────────────────────────────────

COMP_CONFIG: dict[str, dict[str, str]] = {
    "English Premier League":     {"id": "9",   "slug": "Premier-League"},
    "Bundesliga":                 {"id": "20",  "slug": "Bundesliga"},
    "La Liga":                    {"id": "12",  "slug": "La-Liga"},
    "Serie A":                    {"id": "11",  "slug": "Serie-A"},
    "Ligue 1":                    {"id": "13",  "slug": "Ligue-1"},
    "UEFA Champions League":      {"id": "8",   "slug": "Champions-League"},
    "UEFA Europa League":         {"id": "19",  "slug": "Europa-League"},
    "FIFA World Cup":             {"id": "1",   "slug": "World-Cup"},
    "UEFA European Championship": {"id": "676", "slug": "European-Championship"},
    # Nottingham Forest 1977-80: historical First Division (same FBref comp as PL)
    "English First Division / European Cup": {"id": "9", "slug": "First-Division"},
}

# ─────────────────────────────────────────────────────────────────────────────
# FBref stat-type pages
# url_seg   : segment used in the FBref URL after /comps/{id}/{season}/
# table_for : HTML table ID for the "for" (team's own) stats
# table_against : HTML table ID for the opponent stats (used in PPDA)
# ─────────────────────────────────────────────────────────────────────────────

_STAT_PAGES: dict[str, dict[str, str | None]] = {
    "standard":   {
        "url_seg":       "stats",
        "table_for":     "stats_squads_standard_for",
        "table_against": "stats_squads_standard_against",
    },
    "shooting":   {
        "url_seg":       "shooting",
        "table_for":     "stats_squads_shooting_for",
        "table_against": None,
    },
    "passing":    {
        "url_seg":       "passing",
        "table_for":     "stats_squads_passing_for",
        "table_against": "stats_squads_passing_against",
    },
    "possession": {
        "url_seg":       "possession",
        "table_for":     "stats_squads_possession_for",
        "table_against": None,
    },
    "defense":    {
        "url_seg":       "defense",
        "table_for":     "stats_squads_defense_for",
        "table_against": None,
    },
    "keeper":     {
        "url_seg":       "keepers",
        "table_for":     "stats_squads_keeper_for",
        "table_against": None,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# data-stat attribute names we want from each table
# Maps our output column name → FBref data-stat attribute value
# ─────────────────────────────────────────────────────────────────────────────

_WANTED: dict[str, dict[str, str]] = {
    # Standard stats table
    "standard": {
        "mp":            "games",
        "wins":          "wins",
        "draws":         "draws",
        "losses":        "losses",
        "goals_scored":  "goals",
        "goals_conceded": "goals_against",
        "xg":            "xg",
        "xga":           "xga",
        "possession_pct": "possession",
    },
    # Shooting table
    "shooting": {
        "shots_total":         "shots",
        "shots_on_target":     "shots_on_target",
        "shots_on_target_pct": "shots_on_target_pct",
    },
    # Passing table (for team's own passes)
    "passing": {
        "progressive_passes": "passes_progressive",
    },
    # Opponent passing table (used in PPDA numerator)
    "passing_against": {
        "opp_passes": "passes",
    },
    # Possession / pressing table
    "possession": {
        "pressures":          "pressures",
        "pressures_att_third": "pressures_att_third",
        "pressure_regains":   "pressure_regains",
    },
    # Defense table (used in PPDA denominator: tackles + interceptions)
    "defense": {
        "tackles":       "tackles",
        "interceptions": "interceptions",
    },
    # Keeper table
    "keeper": {
        "clean_sheets":     "gk_clean_sheets",
        "clean_sheets_pct": "gk_clean_sheets_pct",
    },
}

# Browser-like headers — FBref requires these; bare Python UA may be blocked
_REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://fbref.com/",
}

FBREF_BASE = "https://fbref.com"
REQUEST_DELAY = 2.0  # seconds between HTTP requests (be polite to FBref)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_fbref_team_stats(
    team_name: str,
    season: str,
    league_key: str,
    data_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch season-level statistics for *team_name* from FBref.com.

    Scrapes six stat-type pages (standard, shooting, passing, possession,
    defence, keepers), extracts the target team's row from each, and
    assembles a single-row DataFrame with all requested metrics.

    Parameters
    ----------
    team_name:
        Team name as it should roughly appear on FBref, e.g. "Leicester City".
        Matching is case-insensitive and uses substring search.
    season:
        Season identifier, e.g. "2015-16", "2022", "2003-04".
    league_key:
        Key matching COMP_CONFIG, e.g. "English Premier League".
        Must be one of the keys defined in this module's COMP_CONFIG dict.
    data_dir:
        Root directory for caching. Defaults to config.PATHS["raw"] / "fbref".
    force_refresh:
        If True, ignore cached HTML and re-fetch from FBref.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with columns:

        team_name, season, league, mp, wins, draws, losses,
        goals_scored, goals_conceded, xg, xga, possession_pct,
        shots_total, shots_on_target, shots_on_target_pct,
        progressive_passes, clean_sheets, clean_sheets_pct,
        pressures, pressures_att_third, pressure_regains,
        tackles, interceptions, ppda

        Columns unavailable for a given season (e.g. xG pre-2014) will
        be present but contain NaN.

    Raises
    ------
    KeyError:
        If *league_key* is not found in COMP_CONFIG.
    ValueError:
        If *team_name* is not found in any of the FBref stat tables.
    requests.exceptions.HTTPError:
        After all tenacity retries are exhausted.

    Examples
    --------
    >>> df = fetch_fbref_team_stats(
    ...     "Leicester City", "2015-16", "English Premier League"
    ... )
    >>> df[["goals_scored", "xg", "possession_pct"]].iloc[0]
    goals_scored        68.0
    xg                  51.0
    possession_pct      46.1
    """
    _data_dir = data_dir or PATHS["raw"] / "fbref"
    _data_dir.mkdir(parents=True, exist_ok=True)
    html_dir = _data_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    # Check the processed-parquet cache first
    parquet_cache = _parquet_cache_path(_data_dir, team_name, season)
    if parquet_cache.exists() and not force_refresh:
        logger.info("Loading cached parquet: %s", parquet_cache)
        return pd.read_parquet(parquet_cache)

    if league_key not in COMP_CONFIG:
        raise KeyError(
            f"Unknown league_key: {league_key!r}. "
            f"Valid keys: {list(COMP_CONFIG.keys())}"
        )

    comp = COMP_CONFIG[league_key]
    season_url = _season_to_url_format(season)
    session = _build_session()

    logger.info("Scraping FBref: %s | %s | %s", team_name, season, league_key)

    stats: dict[str, Any] = {
        "team_name": team_name,
        "season":    season,
        "league":    league_key,
    }

    # ── Scrape each stat-type page ────────────────────────────────────────
    for stat_type, page_cfg in _STAT_PAGES.items():
        url = _build_url(comp["id"], season_url, comp["slug"], page_cfg["url_seg"])
        html = _fetch_html(
            session, url,
            cache_path=html_dir / _html_filename(team_name, season, stat_type),
            force_refresh=force_refresh,
        )
        if html is None:
            logger.warning("Skipping %s — could not fetch %s", stat_type, url)
            continue

        # Extract from team's "for" table
        table_id = page_cfg["table_for"]
        if table_id:
            wanted = _WANTED.get(stat_type, {})
            extracted = _extract_team_row(html, str(table_id), team_name, wanted)
            stats.update(extracted)

        # Extract from opponent "against" table (used for PPDA numerator)
        against_table_id = page_cfg.get("table_against")
        if stat_type == "passing" and against_table_id:
            wanted_against = _WANTED.get("passing_against", {})
            extracted_against = _extract_team_row(
                html, str(against_table_id), team_name, wanted_against
            )
            stats.update(extracted_against)

        time.sleep(REQUEST_DELAY)

    # ── Derived metrics ───────────────────────────────────────────────────
    stats["ppda"] = _compute_ppda(stats)

    # ── Build output DataFrame ────────────────────────────────────────────
    df = pd.DataFrame([stats])
    df = _coerce_numeric(df)

    df.to_parquet(parquet_cache, index=False)
    logger.info("Saved processed stats to %s", parquet_cache)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FBrefScraper class (batch operations + cache management)
# ─────────────────────────────────────────────────────────────────────────────

class FBrefScraper:
    """Batch scraper for FBref team-season statistics.

    Wraps fetch_fbref_team_stats() with convenience methods for scraping
    all case studies defined in config.CASE_STUDIES.

    Parameters
    ----------
    data_dir:
        Root directory for caching. Defaults to PATHS["raw"] / "fbref".
    force_refresh:
        If True, ignore cached HTML on all requests.

    Examples
    --------
        scraper = FBrefScraper()
        df_leicester = scraper.get_season_stats(
            "Leicester City", "English Premier League", "2015-16"
        )
        all_df = scraper.get_all_case_studies()
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        force_refresh: bool = False,
    ) -> None:
        self.data_dir = data_dir or PATHS["raw"] / "fbref"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.force_refresh = force_refresh

    def get_season_stats(
        self,
        team: str,
        league_key: str,
        season: str,
    ) -> pd.DataFrame:
        """Fetch stats for a single team-season.

        Parameters
        ----------
        team:
            Team name (case-insensitive substring match against FBref).
        league_key:
            Must match a key in COMP_CONFIG.
        season:
            Season string, e.g. "2015-16" or "2022".

        Returns
        -------
        pd.DataFrame — single-row with all stat columns.
        """
        return fetch_fbref_team_stats(
            team_name=team,
            season=season,
            league_key=league_key,
            data_dir=self.data_dir,
            force_refresh=self.force_refresh,
        )

    def get_all_case_studies(self) -> pd.DataFrame:
        """Scrape stats for every case study defined in config.CASE_STUDIES.

        Skips teams whose league is not in COMP_CONFIG (logs a warning).
        Failed scrapes are also skipped with a warning rather than
        raising so that partial results are still returned.

        Returns
        -------
        pd.DataFrame — one row per successfully scraped case study.
        """
        frames: list[pd.DataFrame] = []
        for cs in CASE_STUDIES:
            if cs.league not in COMP_CONFIG:
                logger.warning(
                    "Skipping %s: league %r not in COMP_CONFIG.", cs.name, cs.league
                )
                continue
            try:
                df = self.get_season_stats(cs.name, cs.league, cs.season)
                df["case_study"] = True
                frames.append(df)
                logger.info("Scraped: %s (%s)", cs.name, cs.season)
            except Exception as exc:
                logger.warning(
                    "Failed to scrape %s (%s): %s", cs.name, cs.season, exc
                )

        if not frames:
            raise RuntimeError(
                "No case study data was scraped. Check COMP_CONFIG and network."
            )
        return pd.concat(frames, ignore_index=True)

    def clear_cache(self, team: Optional[str] = None, season: Optional[str] = None) -> int:
        """Delete cached HTML and parquet files.

        If *team* and *season* are given, deletes only that team-season.
        If both are None, deletes the entire fbref cache directory.

        Returns the number of files deleted.
        """
        if team and season:
            html_dir = self.data_dir / "html"
            targets = list(html_dir.glob(f"{_safe_name(team)}_{season}*"))
            parquet = _parquet_cache_path(self.data_dir, team, season)
            if parquet.exists():
                targets.append(parquet)
        else:
            targets = list(self.data_dir.rglob("*"))
            targets = [p for p in targets if p.is_file()]

        for p in targets:
            p.unlink(missing_ok=True)
        logger.info("Deleted %d cached files.", len(targets))
        return len(targets)


# ─────────────────────────────────────────────────────────────────────────────
# HTTP helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_session() -> requests.Session:
    """Return a requests Session pre-configured with browser-like headers."""
    session = requests.Session()
    session.headers.update(_REQUEST_HEADERS)
    return session


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    retry=retry_if_exception_type(
        (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
    ),
    reraise=True,
)
def _get_with_retry(session: requests.Session, url: str, timeout: int = 20) -> requests.Response:
    """GET *url* with automatic retry on connection/timeout errors.

    Retries up to 3 times with exponential backoff (2 s → 4 s → 8 s).
    Raises requests.exceptions.HTTPError on 4xx/5xx responses (not retried).

    Parameters
    ----------
    session:
        A pre-configured requests.Session.
    url:
        Target URL.
    timeout:
        Request timeout in seconds.

    Returns
    -------
    requests.Response with a 2xx status code.
    """
    logger.debug("GET %s", url)
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    return response


def _fetch_html(
    session: requests.Session,
    url: str,
    cache_path: Path,
    force_refresh: bool = False,
) -> Optional[str]:
    """Return raw HTML for *url*, using a local file cache.

    If the cache file exists and *force_refresh* is False, returns the
    cached HTML without making a network request.

    Parameters
    ----------
    session:
        Pre-configured requests.Session.
    url:
        FBref page URL.
    cache_path:
        Path where the raw HTML is saved.
    force_refresh:
        If True, always fetch from the network even if cached.

    Returns
    -------
    Raw HTML string, or None if the request failed.
    """
    if cache_path.exists() and not force_refresh:
        logger.debug("HTML cache hit: %s", cache_path.name)
        return cache_path.read_text(encoding="utf-8")

    try:
        response = _get_with_retry(session, url)
    except requests.exceptions.HTTPError as exc:
        logger.error("HTTP error fetching %s: %s", url, exc)
        return None
    except Exception as exc:
        logger.error("Unexpected error fetching %s: %s", url, exc)
        return None

    html = response.text
    cache_path.write_text(html, encoding="utf-8")
    logger.debug("Saved HTML cache: %s", cache_path.name)
    return html


# ─────────────────────────────────────────────────────────────────────────────
# URL helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_url(comp_id: str, season_url: str, slug: str, url_seg: str) -> str:
    """Construct the FBref squad stats URL for a given competition and season.

    FBref URL pattern:
        /en/comps/{comp_id}/{season_url}/{url_seg}/{season_url}-{slug}-Stats

    Examples
    --------
    >>> _build_url("9", "2015-2016", "Premier-League", "stats")
    'https://fbref.com/en/comps/9/2015-2016/stats/2015-2016-Premier-League-Stats'

    >>> _build_url("1", "2022", "World-Cup", "shooting")
    'https://fbref.com/en/comps/1/2022/shooting/2022-World-Cup-Stats'
    """
    return (
        f"{FBREF_BASE}/en/comps/{comp_id}/{season_url}"
        f"/{url_seg}/{season_url}-{slug}-Stats"
    )


def _season_to_url_format(season: str) -> str:
    """Convert a season string to FBref URL format.

    Examples
    --------
    >>> _season_to_url_format("2015-16")
    '2015-2016'
    >>> _season_to_url_format("2022")
    '2022'
    >>> _season_to_url_format("2003-04")
    '2003-2004'
    >>> _season_to_url_format("1977-80")
    '1977-1980'
    """
    if "-" not in season:
        return season  # already a single year, e.g. "2022"

    parts = season.split("-")
    start = parts[0]          # e.g. "2015"
    end_suffix = parts[1]     # e.g. "16"

    # Expand abbreviated end year: "16" → "2016", "80" → "1980"
    if len(end_suffix) == 2:
        century = start[:2]   # "20" or "19"
        end = century + end_suffix
    else:
        end = end_suffix      # already full year

    return f"{start}-{end}"


# ─────────────────────────────────────────────────────────────────────────────
# HTML parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_team_row(
    html: str,
    table_id: str,
    team_name: str,
    wanted: dict[str, str],
) -> dict[str, Any]:
    """Find *team_name* in a FBref squad stats table and extract wanted stats.

    FBref HTML tables use ``data-stat`` attributes on every ``<td>`` cell to
    identify the statistic. This function extracts cells by their
    ``data-stat`` value rather than by column position, which makes it robust
    to table layout changes.

    Parameters
    ----------
    html:
        Raw HTML of the FBref page.
    table_id:
        HTML ``id`` attribute of the target ``<table>`` element,
        e.g. "stats_squads_standard_for".
    team_name:
        Team name to search for (case-insensitive substring match).
    wanted:
        Mapping of {output_col_name: fbref_data_stat_value}.
        Only stats in this dict are returned.

    Returns
    -------
    dict mapping output column names to extracted values (as strings).
    Missing stats are represented as NaN.
    """
    if not wanted:
        return {}

    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", {"id": table_id})
    if table is None:
        logger.debug("Table %r not found in HTML.", table_id)
        return {col: float("nan") for col in wanted}

    tbody = table.find("tbody")
    if tbody is None:
        return {col: float("nan") for col in wanted}

    # Iterate rows looking for the target team
    for row in tbody.find_all("tr"):
        # Skip sub-header rows that FBref inserts into the body
        if "thead" in (row.get("class") or []):
            continue

        # The squad/team name cell — check both "squad" and "team" data-stat
        squad_cell = row.find(["td", "th"], {"data-stat": "squad"})
        if squad_cell is None:
            squad_cell = row.find(["td", "th"], {"data-stat": "team"})
        if squad_cell is None:
            continue

        cell_text = squad_cell.get_text(strip=True)
        if team_name.lower() not in cell_text.lower():
            continue

        # Team row found — extract the wanted stats by data-stat attribute
        result: dict[str, Any] = {}
        for output_col, data_stat_val in wanted.items():
            cell = row.find(["td", "th"], {"data-stat": data_stat_val})
            if cell is None:
                result[output_col] = float("nan")
            else:
                text = cell.get_text(strip=True)
                result[output_col] = text if text not in ("", "N/A", "-") else float("nan")

        logger.debug(
            "Extracted %d stats from %r for %r", len(result), table_id, team_name
        )
        return result

    # Team not found in table
    logger.warning(
        "Team %r not found in table %r. Check FBref spelling.", team_name, table_id
    )
    return {col: float("nan") for col in wanted}


# ─────────────────────────────────────────────────────────────────────────────
# Derived metrics
# ─────────────────────────────────────────────────────────────────────────────

def _compute_ppda(stats: dict[str, Any]) -> float:
    """Compute Passes Per Defensive Action (PPDA) from available stats.

    Formula used
    ------------
        PPDA = opp_passes / (tackles + interceptions)

    A lower PPDA = more aggressive pressing (team allows fewer passes
    before winning the ball back).

    Parameters
    ----------
    stats:
        Dictionary with keys "opp_passes", "tackles", "interceptions"
        as extracted from FBref tables. Missing values are accepted
        (returns NaN if either the numerator or denominator is unavailable).

    Returns
    -------
    float — PPDA value, or NaN if data is insufficient.

    Notes
    -----
    The "true" PPDA (as defined by StatsBomb) uses only passes and
    defensive actions in the opponent's half. FBref provides season totals
    across all zones, so this value is an approximation.
    """
    try:
        opp_passes = float(stats.get("opp_passes", float("nan")))
        tackles = float(stats.get("tackles", float("nan")))
        interceptions = float(stats.get("interceptions", float("nan")))
    except (ValueError, TypeError):
        return float("nan")

    import math
    if any(math.isnan(v) for v in (opp_passes, tackles, interceptions)):
        return float("nan")

    denominator = tackles + interceptions
    if denominator == 0:
        return float("nan")

    return round(opp_passes / denominator, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────

def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all stat columns to numeric types where possible.

    Columns "team_name", "season", "league" are kept as strings.
    All others are converted with pd.to_numeric(errors="coerce").
    """
    str_cols = {"team_name", "season", "league"}
    for col in df.columns:
        if col not in str_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _safe_name(name: str) -> str:
    """Normalise a team name for use in file names."""
    return name.lower().replace(" ", "_").replace("/", "-")


def _parquet_cache_path(data_dir: Path, team: str, season: str) -> Path:
    safe_season = season.replace("/", "-")
    return data_dir / f"{_safe_name(team)}_{safe_season}.parquet"


def _html_filename(team: str, season: str, stat_type: str) -> str:
    safe_season = season.replace("/", "-")
    return f"{_safe_name(team)}_{safe_season}_{stat_type}.html"

