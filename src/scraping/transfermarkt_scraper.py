"""
transfermarkt_scraper.py — Collect squad financial data from Transfermarkt.

Stats collected (per team-season)
----------------------------------
  team_name                 Name as passed in (search query)
  season                    Season start year, e.g. "2015"
  squad_market_value_eur    Total squad market value in EUR
  avg_player_value_eur      Average player market value in EUR
  squad_size                Number of players in squad
  avg_age                   Average age of squad players
  foreign_players           Number of non-domestic players
  top_players               List of top 3 most valuable players:
                              [{"name": str, "value_eur": int, "nationality": str}]

Approach
--------
Transfermarkt does not provide a public API. This module searches for the
team via Transfermarkt's own search endpoint, resolves the canonical club
URL (which embeds the club's numeric ID), then scrapes the squad page for
that club and season.

URL pattern for squad page:
    /team-slug/startseite/verein/{club_id}/saison_id/{year}

Caching
-------
  JSON cache:    data/raw/transfermarkt/{team}_{year}_squad_value.json
  Parquet cache: data/raw/transfermarkt/{team}_{year}_squad_value.parquet

Usage
-----
    # Standalone function
    result = fetch_squad_value("Leicester City", "2015")
    print(result["squad_market_value_eur"])   # e.g. 76_200_000

    # Class-based (batch / case study pipeline)
    scraper = TransfermarktScraper()
    df = scraper.get_squad_value("Leicester City", "English Premier League", "2015")
    all_df = scraper.get_all_case_studies()
"""

from __future__ import annotations

import json
import logging
import re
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

TM_BASE = "https://www.transfermarkt.com"

# Transfermarkt blocks bare Python user-agents; mimic a real Chrome browser.
_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;"
        "q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Referer": "https://www.transfermarkt.com/",
}

REQUEST_DELAY = 4.0   # seconds between HTTP requests (Transfermarkt is strict)
TOP_PLAYERS_N = 3     # how many top-valued players to record


# ─────────────────────────────────────────────────────────────────────────────
# Public standalone function
# ─────────────────────────────────────────────────────────────────────────────

def fetch_squad_value(
    team_name: str,
    season: str,
    data_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch squad financial data for *team_name* in *season* from Transfermarkt.

    Steps
    -----
    1. Check JSON cache — return immediately if already scraped.
    2. Search Transfermarkt for the team name to resolve the canonical
       club URL (which contains the numeric club ID).
    3. Scrape the squad page at
       ``/team-slug/startseite/verein/{club_id}/saison_id/{season}``
    4. Parse the squad table rows for player names, values, ages,
       nationalities.
    5. Aggregate into summary stats and cache as JSON + parquet.

    Parameters
    ----------
    team_name:
        Team name, e.g. ``"Leicester City"``.  Case-insensitive substring
        match is used against Transfermarkt search results.
    season:
        Season *start year* as a 4-digit string, e.g. ``"2015"`` for the
        2015-16 season, or ``"2022"`` for a single-year tournament.
    data_dir:
        Cache root directory.  Defaults to ``config.PATHS["raw"] / "transfermarkt"``.
    force_refresh:
        If ``True``, ignore cached files and re-scrape.

    Returns
    -------
    dict with keys:

    ==================== ========================================================
    Key                  Value
    ==================== ========================================================
    team_name            str — as passed in
    season               str — as passed in
    squad_market_value_eur  int | None — total squad value (EUR)
    avg_player_value_eur    int | None — mean per-player value (EUR)
    squad_size              int | None — number of players in squad
    avg_age                 float | None — average player age
    foreign_players         int | None — number of non-domestic players
    top_players             list[dict] — top N most valuable players,
                            each with keys: name, value_eur, nationality
    club_id                 str | None — Transfermarkt numeric club ID
    squad_url               str | None — scraped squad page URL
    ==================== ========================================================

    Missing / unparseable values are ``None`` rather than raising.

    Raises
    ------
    requests.exceptions.HTTPError
        After all tenacity retries are exhausted (3 attempts).

    Examples
    --------
    >>> result = fetch_squad_value("Leicester City", "2015")
    >>> result["squad_market_value_eur"]
    76200000
    >>> result["top_players"][0]
    {'name': 'Riyad Mahrez', 'value_eur': 15000000, 'nationality': 'Algeria'}
    """
    _data_dir = data_dir or PATHS["raw"] / "transfermarkt"
    _data_dir.mkdir(parents=True, exist_ok=True)

    json_cache = _json_cache_path(_data_dir, team_name, season)
    parquet_cache = _parquet_cache_path(_data_dir, team_name, season)

    # ── 1. Return from cache if available ────────────────────────────────
    if json_cache.exists() and not force_refresh:
        logger.info("Loading TM cache: %s", json_cache.name)
        with json_cache.open(encoding="utf-8") as f:
            return json.load(f)

    session = _build_session()

    result: dict[str, Any] = {
        "team_name":              team_name,
        "season":                 season,
        "squad_market_value_eur": None,
        "avg_player_value_eur":   None,
        "squad_size":             None,
        "avg_age":                None,
        "foreign_players":        None,
        "top_players":            [],
        "club_id":                None,
        "squad_url":              None,
    }

    # ── 2. Search for the team to get its canonical club ID ──────────────
    club_id, club_slug = _search_club(session, team_name)
    if club_id is None:
        logger.warning("Could not find club ID for %r on Transfermarkt.", team_name)
        _save_cache(result, json_cache, parquet_cache)
        return result

    result["club_id"] = club_id
    time.sleep(REQUEST_DELAY)

    # ── 3. Scrape the squad page for this club and season ────────────────
    squad_url = f"{TM_BASE}/{club_slug}/startseite/verein/{club_id}/saison_id/{season}"
    result["squad_url"] = squad_url
    logger.info("Scraping TM squad page: %s", squad_url)

    html = _fetch_html(session, squad_url)
    if html is None:
        logger.warning("Could not fetch squad page for %r (%s).", team_name, season)
        _save_cache(result, json_cache, parquet_cache)
        return result

    time.sleep(REQUEST_DELAY)

    # ── 4. Parse the squad table ─────────────────────────────────────────
    soup = BeautifulSoup(html, "lxml")
    players = _parse_squad_table(soup)

    if not players:
        logger.warning("No player rows found for %r (%s).", team_name, season)
        _save_cache(result, json_cache, parquet_cache)
        return result

    # ── 5. Aggregate stats ───────────────────────────────────────────────
    values = [p["value_eur"] for p in players if p["value_eur"] is not None]
    ages   = [p["age"]       for p in players if p["age"]       is not None]
    foreign_count = sum(1 for p in players if p.get("is_foreign"))

    result["squad_size"]             = len(players)
    result["squad_market_value_eur"] = sum(values) if values else None
    result["avg_player_value_eur"]   = (
        round(sum(values) / len(values)) if values else None
    )
    result["avg_age"]       = round(sum(ages) / len(ages), 1) if ages else None
    result["foreign_players"] = foreign_count

    # Top N most valuable players
    valued_players = sorted(
        [p for p in players if p["value_eur"] is not None],
        key=lambda p: p["value_eur"],  # type: ignore[arg-type]
        reverse=True,
    )
    result["top_players"] = [
        {
            "name":        p["name"],
            "value_eur":   p["value_eur"],
            "nationality": p.get("nationality"),
        }
        for p in valued_players[:TOP_PLAYERS_N]
    ]

    _save_cache(result, json_cache, parquet_cache)
    logger.info(
        "TM scrape complete: %s (%s) — squad value €%s, %d players",
        team_name, season,
        f"{result['squad_market_value_eur']:,}" if result["squad_market_value_eur"] else "N/A",
        result["squad_size"],
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TransfermarktScraper class (batch operations)
# ─────────────────────────────────────────────────────────────────────────────

class TransfermarktScraper:
    """Batch scraper for Transfermarkt squad financial data.

    Wraps fetch_squad_value() with convenience methods for scraping all
    case studies defined in config.CASE_STUDIES.

    Parameters
    ----------
    data_dir:
        Cache root directory.  Defaults to PATHS["raw"] / "transfermarkt".
    force_refresh:
        If True, ignore all cached files on every request.

    Examples
    --------
        scraper = TransfermarktScraper()
        df = scraper.get_squad_value("Leicester City",
                                      "English Premier League", "2015")
        all_df = scraper.get_all_case_studies()
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        force_refresh: bool = False,
    ) -> None:
        self.data_dir = data_dir or PATHS["raw"] / "transfermarkt"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.force_refresh = force_refresh

    def get_squad_value(
        self,
        team: str,
        league_key: str,   # kept for API compatibility; not used in URL construction
        year: str,
    ) -> pd.DataFrame:
        """Fetch squad value data for a single team-season as a DataFrame.

        Parameters
        ----------
        team:
            Team name (case-insensitive Transfermarkt search).
        league_key:
            Competition name (stored in output; not used for URL routing).
        year:
            Season start year, e.g. "2015".

        Returns
        -------
        pd.DataFrame — single row with squad financial columns.
        """
        # Return parquet cache directly if already fully processed
        parquet_cache = _parquet_cache_path(self.data_dir, team, year)
        if parquet_cache.exists() and not self.force_refresh:
            logger.info("Loading parquet cache: %s", parquet_cache.name)
            return pd.read_parquet(parquet_cache)

        result = fetch_squad_value(
            team_name=team,
            season=year,
            data_dir=self.data_dir,
            force_refresh=self.force_refresh,
        )
        # top_players is a list — serialise to JSON string for parquet storage
        flat = {k: v for k, v in result.items() if k != "top_players"}
        flat["top_players_json"] = json.dumps(result["top_players"])
        flat["league"] = league_key
        df = pd.DataFrame([flat])
        return df

    def get_all_case_studies(self) -> pd.DataFrame:
        """Fetch squad value data for every case study in config.CASE_STUDIES.

        Skips individual failures with a warning so partial results are
        still returned.

        Returns
        -------
        pd.DataFrame — one row per successfully scraped case study.
        """
        frames: list[pd.DataFrame] = []
        for cs in CASE_STUDIES:
            year = cs.season.split("-")[0]   # "2015-16" → "2015"
            try:
                df = self.get_squad_value(cs.name, cs.league, year)
                df["case_study"] = True
                frames.append(df)
                logger.info("TM scraped: %s (%s)", cs.name, year)
            except Exception as exc:
                logger.warning(
                    "Failed TM scrape for %s (%s): %s", cs.name, year, exc
                )

        if not frames:
            raise RuntimeError(
                "No case study data scraped from Transfermarkt. "
                "Check network access and club search results."
            )
        return pd.concat(frames, ignore_index=True)

    def _cache_path(self, team: str, year: str, data_type: str) -> Path:
        """Return legacy parquet cache path (kept for test compatibility)."""
        return _parquet_cache_path(self.data_dir, team, year)


# ─────────────────────────────────────────────────────────────────────────────
# HTTP helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_session() -> requests.Session:
    """Return a requests.Session with browser-like headers pre-set."""
    session = requests.Session()
    session.headers.update(_HEADERS)
    return session


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=20),
    retry=retry_if_exception_type(
        (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
    ),
    reraise=True,
)
def _get_with_retry(
    session: requests.Session,
    url: str,
    params: Optional[dict[str, str]] = None,
    timeout: int = 20,
) -> requests.Response:
    """GET *url* with automatic retry on transient errors.

    Retries up to 3 times with exponential back-off (4 s → 8 s → 16 s).
    4xx/5xx responses are raised immediately (not retried) to surface
    issues like 429 Too Many Requests.
    """
    logger.debug("GET %s params=%s", url, params)
    response = session.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response


def _fetch_html(
    session: requests.Session,
    url: str,
    params: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Fetch *url* and return raw HTML, or None on error."""
    try:
        response = _get_with_retry(session, url, params=params)
        return response.text
    except requests.exceptions.HTTPError as exc:
        logger.error("HTTP error for %s: %s", url, exc)
    except Exception as exc:
        logger.error("Unexpected error for %s: %s", url, exc)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Club search
# ─────────────────────────────────────────────────────────────────────────────

def _search_club(
    session: requests.Session,
    team_name: str,
) -> tuple[Optional[str], Optional[str]]:
    """Search Transfermarkt for *team_name* and return (club_id, club_slug).

    Transfermarkt's search returns a page with links of the form:
        /club-name/startseite/verein/{numeric_id}

    We extract the first (most relevant) match whose display name contains
    *team_name* (case-insensitive).

    Parameters
    ----------
    session:
        Pre-configured requests.Session.
    team_name:
        Team name to search for.

    Returns
    -------
    (club_id, club_slug) — both are strings extracted from the result URL.
    Returns (None, None) if no match is found.
    """
    search_url = f"{TM_BASE}/schnellsuche/ergebnis/schnellsuche"
    params = {"query": team_name, "Verein_page": "0"}

    html = _fetch_html(session, search_url, params=params)
    if html is None:
        return None, None

    soup = BeautifulSoup(html, "lxml")

    # Transfermarkt search results: club links appear in <td class="hauptlink">
    # inside the "Vereine" (clubs) results section.
    # Link href pattern: /club-name/startseite/verein/{id}
    club_link_pattern = re.compile(r"^/[^/]+/startseite/verein/(\d+)$")

    for td in soup.find_all("td", class_="hauptlink"):
        a_tag = td.find("a", href=club_link_pattern)
        if a_tag is None:
            continue

        link_text = a_tag.get_text(strip=True)
        href: str = a_tag["href"]

        # Case-insensitive partial match: "Leicester City" in "Leicester City FC"
        if team_name.lower() not in link_text.lower():
            continue

        match = club_link_pattern.match(href)
        if match:
            club_id = match.group(1)                     # e.g. "1003"
            club_slug = href.split("/")[1]               # e.g. "leicester-city"
            logger.debug("Resolved %r → id=%s slug=%s", team_name, club_id, club_slug)
            return club_id, club_slug

    logger.warning("No Transfermarkt club match for %r.", team_name)
    return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Squad table parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_squad_table(soup: BeautifulSoup) -> list[dict[str, Any]]:
    """Extract per-player rows from the Transfermarkt squad page.

    Transfermarkt squad pages contain a table with class "items".
    Each data row (``<tr class="odd">`` or ``<tr class="even">``) has:

    - Player name in ``<td class="hauptlink"><a>``
    - Nationality as a flag image: ``<img class="flaggenrahmen" title="Nationality">``
    - Age in the ``<td>`` that follows the nationality cell
    - Market value in ``<td class="rechts hauptlink">``
    - Whether the player is foreign is inferred from nationality vs. squad
      (we flag it if they have exactly one nationality cell and it differs
      from the domestic flag — approximated by presence of a flag title).

    Parameters
    ----------
    soup:
        BeautifulSoup parse tree of the squad page HTML.

    Returns
    -------
    list of dicts with keys:
        name (str), value_eur (int|None), age (int|None),
        nationality (str|None), is_foreign (bool)
    """
    players: list[dict[str, Any]] = []

    # The squad table has class "items" — Transfermarkt's standard table class
    table = soup.find("table", class_="items")
    if table is None:
        logger.debug("No .items table found on squad page.")
        return players

    tbody = table.find("tbody")
    if tbody is None:
        return players

    for row in tbody.find_all("tr", class_=["odd", "even"]):
        player: dict[str, Any] = {
            "name":        None,
            "value_eur":   None,
            "age":         None,
            "nationality": None,
            "is_foreign":  False,
        }

        # ── Player name ──────────────────────────────────────────────────
        # Name sits in the first <td class="hauptlink"> containing an <a> tag.
        name_td = row.find("td", class_="hauptlink")
        if name_td:
            name_a = name_td.find("a")
            if name_a:
                player["name"] = name_a.get_text(strip=True)

        if player["name"] is None:
            # Skip rows that aren't player rows (e.g. sub-headers)
            continue

        # ── Nationality ──────────────────────────────────────────────────
        # Nationality flags are <img class="flaggenrahmen"> with a title attribute.
        flag_img = row.find("img", class_="flaggenrahmen")
        if flag_img:
            player["nationality"] = flag_img.get("title") or None
            # A player is "foreign" if they have a nationality listed
            # (domestic players may or may not have a flag; this is a proxy).
            player["is_foreign"] = player["nationality"] is not None

        # ── Age ──────────────────────────────────────────────────────────
        # Age appears in a <td> whose text is a number between 15 and 45.
        # We scan all tds and take the first that looks like an age.
        for td in row.find_all("td"):
            text = td.get_text(strip=True)
            if re.match(r"^\d{2}$", text):
                age_candidate = int(text)
                if 15 <= age_candidate <= 45:
                    player["age"] = age_candidate
                    break

        # ── Market value ─────────────────────────────────────────────────
        # Market value is in <td class="rechts hauptlink">.
        # Text examples: "€15.00m", "€500k", "€1.50m", "-" (unknown).
        value_td = row.find("td", class_=re.compile(r"rechts.*hauptlink|hauptlink.*rechts"))
        if value_td:
            player["value_eur"] = _parse_value(value_td.get_text(strip=True))

        players.append(player)

    logger.debug("Parsed %d player rows from squad table.", len(players))
    return players


# ─────────────────────────────────────────────────────────────────────────────
# Value string parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_value(text: str) -> Optional[int]:
    """Convert a Transfermarkt value string to an integer EUR amount.

    Handles formats:
        "€15.00m"   → 15_000_000
        "€1.50m"    → 1_500_000
        "€500k"     → 500_000
        "€250k"     → 250_000
        "-"         → None
        ""          → None

    Parameters
    ----------
    text:
        Raw text from the market value cell (stripped of whitespace).

    Returns
    -------
    Integer EUR value, or None if unparseable.
    """
    if not text or text in ("-", "N/A", "?"):
        return None

    # Remove currency symbol and whitespace
    text = text.replace("€", "").replace(",", ".").strip()

    # Match numeric value followed by optional multiplier suffix
    match = re.match(r"^([\d.]+)\s*([mk]?)$", text, re.IGNORECASE)
    if not match:
        return None

    try:
        number = float(match.group(1))
        suffix = match.group(2).lower()
        if suffix == "m":
            return round(number * 1_000_000)
        elif suffix == "k":
            return round(number * 1_000)
        else:
            return round(number)
    except ValueError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save_cache(
    result: dict[str, Any],
    json_path: Path,
    parquet_path: Path,
) -> None:
    """Persist *result* to both JSON and parquet formats."""
    # JSON — preserves list structure of top_players
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.debug("Saved JSON cache: %s", json_path.name)

    # Parquet — serialise top_players list to a JSON string column
    flat = {k: v for k, v in result.items() if k != "top_players"}
    flat["top_players_json"] = json.dumps(result.get("top_players", []))
    pd.DataFrame([flat]).to_parquet(parquet_path, index=False)
    logger.debug("Saved parquet cache: %s", parquet_path.name)


def _safe_name(name: str) -> str:
    """Normalise a name for use in file names."""
    return name.lower().replace(" ", "_").replace("/", "-")


def _json_cache_path(data_dir: Path, team: str, year: str) -> Path:
    return data_dir / f"{_safe_name(team)}_{year}_squad_value.json"


def _parquet_cache_path(data_dir: Path, team: str, year: str) -> Path:
    return data_dir / f"{_safe_name(team)}_{year}_squad_value.parquet"
