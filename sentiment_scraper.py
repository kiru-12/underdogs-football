"""
sentiment_scraper.py — Pre-season media sentiment collection + VADER scoring.

Pipeline
--------
  1. For each case study in config.CASE_STUDIES, determine the 3-month window
     immediately before their successful season started.
  2. Query the NewsAPI (newsapi-python) for up to 20 headlines + descriptions
     per team using targeted search queries.
  3. Save raw JSON responses to data/raw/news/<team_slug>_<season>.json.
  4. Score every headline + description with VADER (nltk) —
     compound, positive, negative, neutral.
  5. Aggregate per-team: mean compound → media_sentiment_score.
  6. Save final scores to data/processed/sentiment_scores.csv.

NewsAPI notes
-------------
  • Free plan covers only the last 30 days of articles.  Teams from historical
    seasons (1992, 2002, 2004 etc.) will return 0 results — handled gracefully.
  • Paid plans support up to 5 years of history.
  • API key is read exclusively from the NEWSAPI_KEY environment variable.
    Never hard-code it.

Setup
-----
    pip install newsapi-python nltk
    set NEWSAPI_KEY=your_api_key_here          # Windows
    export NEWSAPI_KEY=your_api_key_here       # macOS / Linux
    python sentiment_scraper.py

Outputs
-------
    data/raw/news/<team_slug>_<season>.json        (one file per team)
    data/processed/sentiment_scores.csv
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import nltk
import pandas as pd
from newsapi import NewsApiClient
from newsapi.newsapi_exception import NewsAPIException
from nltk.sentiment.vader import SentimentIntensityAnalyzer

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import CASE_STUDIES, PATHS

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sentiment_scraper")

# ── Paths ─────────────────────────────────────────────────────────────────────
NEWS_RAW_DIR  = PATHS["raw"] / "news"
SCORES_CSV    = PATHS["processed"] / "sentiment_scores.csv"

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_ARTICLES_PER_TEAM = 20
PRE_SEASON_DAYS       = 90      # 3-month look-back window
RATE_LIMIT_SLEEP_SEC  = 1.0     # polite pause between NewsAPI calls


# ── Season start dates ────────────────────────────────────────────────────────
# Keyed by (team_name, season).  Each value is the date the competition began.
# The collection window is [season_start - 90 days, season_start - 1 day].

SEASON_START_DATES: dict[tuple[str, str], date] = {
    ("Leicester City",   "2015-16"): date(2015, 8,  8),
    ("Morocco",          "2022"):    date(2022, 11, 20),
    ("Bayer Leverkusen", "2023-24"): date(2023, 8,  18),
    ("Greece",           "2004"):    date(2004, 6,  12),
    ("FC Porto",         "2003-04"): date(2003, 9,  16),
    ("Denmark",          "1992"):    date(1992, 6,  10),
    ("Iceland",          "2016"):    date(2016, 6,  10),
    ("South Korea",      "2002"):    date(2002, 5,  31),
    ("Nottingham Forest","1977-80"): date(1977, 8,  13),
}

# NewsAPI supports queries no older than ~1 month on free plans, ~5 years on paid.
# Articles before this date will always return 0 results on free accounts.
NEWSAPI_EARLIEST_FREE = date.today() - timedelta(days=30)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _team_slug(name: str, season: str) -> str:
    """Return a filesystem-safe slug, e.g. 'leicester_city_2015-16'."""
    return f"{name.lower().replace(' ', '_')}_{season}"


def _search_query(team_name: str) -> str:
    """Build a focused NewsAPI query for pre-season coverage of a team."""
    return f'"{team_name}" football season preview'


def _collection_window(team_name: str, season: str) -> Optional[tuple[date, date]]:
    """Return (from_date, to_date) for the 3-month pre-season window.

    Returns None if the team/season combination is not in SEASON_START_DATES.
    """
    key = (team_name, season)
    start = SEASON_START_DATES.get(key)
    if start is None:
        return None
    to_date   = start - timedelta(days=1)
    from_date = start - timedelta(days=PRE_SEASON_DAYS)
    return from_date, to_date


def _is_within_newsapi_range(from_date: date) -> bool:
    """Return True if *from_date* is recent enough for the NewsAPI free tier."""
    return from_date >= NEWSAPI_EARLIEST_FREE


def _raw_cache_path(team_name: str, season: str) -> Path:
    return NEWS_RAW_DIR / f"{_team_slug(team_name, season)}.json"


# ── NLTK / VADER setup ────────────────────────────────────────────────────────

def _ensure_vader() -> SentimentIntensityAnalyzer:
    """Download VADER lexicon if needed and return a ready analyser."""
    try:
        SentimentIntensityAnalyzer()          # check if already downloaded
    except LookupError:
        logger.info("Downloading VADER lexicon …")
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()


# ── NewsAPI collection ────────────────────────────────────────────────────────

def collect_articles(api: NewsApiClient, team_name: str, season: str) -> list[dict]:
    """Fetch up to MAX_ARTICLES_PER_TEAM articles from NewsAPI.

    Returns a (possibly empty) list of article dicts.
    Writes the raw response to data/raw/news/ regardless of content.
    """
    cache_path = _raw_cache_path(team_name, season)

    # ── Use cache if it already exists ───────────────────────────────────
    if cache_path.exists():
        logger.info("[%s %s] Loading cached articles from %s",
                    team_name, season, cache_path.name)
        with cache_path.open(encoding="utf-8") as fh:
            return json.load(fh).get("articles", [])

    window = _collection_window(team_name, season)
    if window is None:
        logger.warning("[%s %s] No season start date defined — skipping.",
                       team_name, season)
        _write_empty_cache(cache_path, team_name, season, reason="no_start_date")
        return []

    from_date, to_date = window

    # ── Warn about historical data limitations on free plan ───────────────
    if not _is_within_newsapi_range(from_date):
        logger.warning(
            "[%s %s] Pre-season window %s → %s predates NewsAPI free-plan "
            "coverage (~30 days). Expect 0 results unless using a paid plan.",
            team_name, season, from_date, to_date,
        )

    query = _search_query(team_name)
    logger.info("[%s %s] Querying NewsAPI: '%s'  (%s → %s)",
                team_name, season, query, from_date, to_date)

    try:
        response = api.get_everything(
            q=query,
            from_param=from_date.isoformat(),
            to=to_date.isoformat(),
            language="en",
            sort_by="relevancy",
            page_size=MAX_ARTICLES_PER_TEAM,
            page=1,
        )
    except NewsAPIException as exc:
        # 426 = upgrade required (historical data on free plan)
        if "426" in str(exc) or "upgradeRequired" in str(exc):
            logger.warning(
                "[%s %s] NewsAPI returned 426 (upgrade required) — "
                "historical data not available on free plan.",
                team_name, season,
            )
            _write_empty_cache(cache_path, team_name, season,
                               reason="newsapi_upgrade_required")
            return []
        # 429 = rate limit
        if "429" in str(exc) or "rateLimited" in str(exc):
            logger.error(
                "[%s %s] Rate limit hit. Waiting 60 s then retrying once …",
                team_name, season,
            )
            time.sleep(60)
            try:
                response = api.get_everything(
                    q=query,
                    from_param=from_date.isoformat(),
                    to=to_date.isoformat(),
                    language="en",
                    sort_by="relevancy",
                    page_size=MAX_ARTICLES_PER_TEAM,
                    page=1,
                )
            except NewsAPIException as retry_exc:
                logger.error("[%s %s] Retry failed: %s", team_name, season, retry_exc)
                _write_empty_cache(cache_path, team_name, season, reason="rate_limited")
                return []
        else:
            logger.error("[%s %s] NewsAPI error: %s", team_name, season, exc)
            _write_empty_cache(cache_path, team_name, season, reason=str(exc))
            return []

    articles = response.get("articles", [])
    logger.info("[%s %s] Received %d articles.", team_name, season, len(articles))

    # ── Persist raw response ──────────────────────────────────────────────
    payload = {
        "team":       team_name,
        "season":     season,
        "query":      query,
        "from_date":  from_date.isoformat(),
        "to_date":    to_date.isoformat(),
        "total_results": response.get("totalResults", 0),
        "articles":   articles,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    logger.info("[%s %s] Raw JSON saved → %s", team_name, season, cache_path.name)

    return articles


def _write_empty_cache(path: Path, team: str, season: str, reason: str) -> None:
    """Write a placeholder JSON so subsequent runs skip the API call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"team": team, "season": season, "articles": [], "skip_reason": reason},
            fh, indent=2,
        )


# ── VADER scoring ─────────────────────────────────────────────────────────────

def score_articles(
    articles: list[dict],
    analyser: SentimentIntensityAnalyzer,
) -> list[dict]:
    """Return per-article VADER scores for headline + description text."""
    scored = []
    for art in articles:
        title = art.get("title") or ""
        desc  = art.get("description") or ""
        text  = f"{title}. {desc}".strip(". ")
        if not text:
            continue
        scores = analyser.polarity_scores(text)
        scored.append({
            "title":     title,
            "description": desc,
            "published_at": art.get("publishedAt", ""),
            "source":    (art.get("source") or {}).get("name", ""),
            "compound":  scores["compound"],
            "positive":  scores["pos"],
            "negative":  scores["neg"],
            "neutral":   scores["neu"],
        })
    return scored


def aggregate_team_sentiment(scored: list[dict]) -> dict:
    """Average VADER compound score across all articles for one team."""
    if not scored:
        return {
            "article_count":        0,
            "compound_avg":         None,
            "positive_avg":         None,
            "negative_avg":         None,
            "neutral_avg":          None,
            "media_sentiment_score": None,
        }
    df = pd.DataFrame(scored)
    return {
        "article_count":         len(df),
        "compound_avg":          round(df["compound"].mean(), 4),
        "positive_avg":          round(df["positive"].mean(), 4),
        "negative_avg":          round(df["negative"].mean(), 4),
        "neutral_avg":           round(df["neutral"].mean(), 4),
        "media_sentiment_score": round(df["compound"].mean(), 4),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── NewsAPI key from environment — never hard-coded ───────────────────
    api_key = os.environ.get("NEWSAPI_KEY", "").strip()
    if not api_key:
        logger.error(
            "NEWSAPI_KEY environment variable is not set.\n"
            "  Windows : set NEWSAPI_KEY=your_key\n"
            "  macOS/Linux: export NEWSAPI_KEY=your_key\n"
            "Get a free key at https://newsapi.org/register"
        )
        sys.exit(1)

    api      = NewsApiClient(api_key=api_key)
    analyser = _ensure_vader()

    NEWS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    PATHS["processed"].mkdir(parents=True, exist_ok=True)

    results = []

    for cs in CASE_STUDIES:
        logger.info("─" * 55)
        logger.info("Processing: %s  (%s)", cs.name, cs.season)

        # 1. Fetch / load articles
        articles = collect_articles(api, cs.name, cs.season)
        time.sleep(RATE_LIMIT_SLEEP_SEC)   # respect rate limit between calls

        # 2. VADER scoring
        scored = score_articles(articles, analyser)

        # 3. Aggregate
        agg = aggregate_team_sentiment(scored)

        row = {
            "team":   cs.name,
            "season": cs.season,
            "league": cs.league,
            **agg,
        }
        results.append(row)

        status = (
            f"{agg['article_count']} articles  |  "
            f"sentiment = {agg['media_sentiment_score']}"
        )
        logger.info("[%s %s] %s", cs.name, cs.season, status)

    # ── Save CSV ──────────────────────────────────────────────────────────
    df_out = pd.DataFrame(results, columns=[
        "team", "season", "league",
        "article_count", "compound_avg", "positive_avg",
        "negative_avg", "neutral_avg", "media_sentiment_score",
    ])

    df_out.to_csv(SCORES_CSV, index=False)
    logger.info("─" * 55)
    logger.info("Saved sentiment scores → %s", SCORES_CSV)
    logger.info("\n%s", df_out[["team", "season", "article_count",
                                 "media_sentiment_score"]].to_string(index=False))

    teams_with_data    = df_out["article_count"].gt(0).sum()
    teams_without_data = df_out["article_count"].eq(0).sum()
    logger.info(
        "\nSummary: %d teams with articles, %d without "
        "(historical seasons not covered by free NewsAPI plan).",
        teams_with_data, teams_without_data,
    )


if __name__ == "__main__":
    main()
