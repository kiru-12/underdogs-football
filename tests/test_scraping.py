"""
test_scraping.py — Unit tests for the scraping layer.

Tests use mocked HTTP responses so no real network calls are made.
"""

import json
import math
import pytest
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch
from bs4 import BeautifulSoup

from src.scraping.fbref_scraper import (
    FBrefScraper,
    fetch_fbref_team_stats,
    _season_to_url_format,
    _build_url,
    _compute_ppda,
    _extract_team_row,
)
from src.scraping.transfermarkt_scraper import (
    TransfermarktScraper,
    fetch_squad_value,
    _parse_value,
    _parse_squad_table,
)


# ─────────────────────────────────────────────────────────────────────────────
# URL / season helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestSeasonToUrlFormat:
    def test_two_digit_suffix(self):
        assert _season_to_url_format("2015-16") == "2015-2016"

    def test_two_digit_suffix_nineties(self):
        assert _season_to_url_format("1977-80") == "1977-1980"

    def test_single_year_tournament(self):
        assert _season_to_url_format("2022") == "2022"

    def test_already_full_year(self):
        assert _season_to_url_format("2003-04") == "2003-2004"


class TestBuildUrl:
    def test_premier_league(self):
        url = _build_url("9", "2015-2016", "Premier-League", "stats")
        assert "fbref.com" in url
        assert "/9/2015-2016/stats/" in url
        assert "Premier-League-Stats" in url

    def test_world_cup_shooting(self):
        url = _build_url("1", "2022", "World-Cup", "shooting")
        assert "/1/2022/shooting/" in url
        assert "World-Cup-Stats" in url


# ─────────────────────────────────────────────────────────────────────────────
# PPDA computation
# ─────────────────────────────────────────────────────────────────────────────

class TestComputePPDA:
    def test_basic_computation(self):
        stats = {"opp_passes": 400, "tackles": 15, "interceptions": 10}
        ppda = _compute_ppda(stats)
        assert ppda == pytest.approx(400 / 25, rel=1e-3)

    def test_returns_nan_when_denominator_zero(self):
        import math
        stats = {"opp_passes": 400, "tackles": 0, "interceptions": 0}
        assert math.isnan(_compute_ppda(stats))

    def test_returns_nan_when_data_missing(self):
        import math
        assert math.isnan(_compute_ppda({}))
        assert math.isnan(_compute_ppda({"opp_passes": 400}))


# ─────────────────────────────────────────────────────────────────────────────
# HTML parsing
# ─────────────────────────────────────────────────────────────────────────────

_SAMPLE_HTML = """
<html><body>
<table id="stats_squads_standard_for">
  <thead><tr><th>Squad</th><th>MP</th><th>xG</th></tr></thead>
  <tbody>
    <tr>
      <td data-stat="squad">Leicester City</td>
      <td data-stat="games">38</td>
      <td data-stat="xg">51.0</td>
      <td data-stat="possession">46.1</td>
    </tr>
    <tr>
      <td data-stat="squad">Manchester City</td>
      <td data-stat="games">38</td>
      <td data-stat="xg">72.3</td>
      <td data-stat="possession">62.5</td>
    </tr>
  </tbody>
</table>
</body></html>
"""


class TestExtractTeamRow:
    def test_finds_correct_team(self):
        wanted = {"mp": "games", "xg": "xg", "possession_pct": "possession"}
        result = _extract_team_row(
            _SAMPLE_HTML, "stats_squads_standard_for", "Leicester City", wanted
        )
        assert result["mp"] == "38"
        assert result["xg"] == "51.0"
        assert result["possession_pct"] == "46.1"

    def test_case_insensitive_match(self):
        wanted = {"xg": "xg"}
        result = _extract_team_row(
            _SAMPLE_HTML, "stats_squads_standard_for", "leicester city", wanted
        )
        assert result["xg"] == "51.0"

    def test_missing_team_returns_nans(self):
        import math
        wanted = {"xg": "xg"}
        result = _extract_team_row(
            _SAMPLE_HTML, "stats_squads_standard_for", "Nonexistent FC", wanted
        )
        assert math.isnan(result["xg"])

    def test_missing_table_returns_nans(self):
        import math
        wanted = {"xg": "xg"}
        result = _extract_team_row(
            _SAMPLE_HTML, "wrong_table_id", "Leicester City", wanted
        )
        assert math.isnan(result["xg"])


# ─────────────────────────────────────────────────────────────────────────────
# FBrefScraper cache integration
# ─────────────────────────────────────────────────────────────────────────────

class TestFBrefScraper:
    def test_loads_from_parquet_cache(self, tmp_path):
        scraper = FBrefScraper(data_dir=tmp_path)
        dummy_df = pd.DataFrame([{
            "team_name": "Leicester City", "season": "2015-16",
            "xg": 51.0, "ppda": 8.3,
        }])
        cache = tmp_path / "leicester_city_2015-16.parquet"
        dummy_df.to_parquet(cache, index=False)

        result = scraper.get_season_stats(
            "Leicester City", "English Premier League", "2015-16"
        )
        pd.testing.assert_frame_equal(result, dummy_df)

    def test_clear_cache_deletes_files(self, tmp_path):
        scraper = FBrefScraper(data_dir=tmp_path)
        f = tmp_path / "leicester_city_2015-16.parquet"
        f.write_text("dummy")
        deleted = scraper.clear_cache("Leicester City", "2015-16")
        assert deleted >= 1
        assert not f.exists()


# ─────────────────────────────────────────────────────────────────────────────
# Transfermarkt — value string parsing
# ─────────────────────────────────────────────────────────────────────────────

class TestParseValue:
    def test_millions(self):
        assert _parse_value("€15.00m") == 15_000_000

    def test_millions_short(self):
        assert _parse_value("€1.50m") == 1_500_000

    def test_thousands(self):
        assert _parse_value("€500k") == 500_000

    def test_dash_returns_none(self):
        assert _parse_value("-") is None

    def test_empty_returns_none(self):
        assert _parse_value("") is None

    def test_unknown_returns_none(self):
        assert _parse_value("?") is None

    def test_no_suffix(self):
        # Raw integer value without suffix
        assert _parse_value("€5000000") == 5_000_000


# ─────────────────────────────────────────────────────────────────────────────
# Transfermarkt — squad table parsing
# ─────────────────────────────────────────────────────────────────────────────

_TM_SQUAD_HTML = """
<html><body>
<table class="items">
  <tbody>
    <tr class="odd">
      <td class="hauptlink"><a href="/player/1">Jamie Vardy</a></td>
      <td><img class="flaggenrahmen" title="England" /></td>
      <td>29</td>
      <td class="rechts hauptlink">€10.00m</td>
    </tr>
    <tr class="even">
      <td class="hauptlink"><a href="/player/2">Riyad Mahrez</a></td>
      <td><img class="flaggenrahmen" title="Algeria" /></td>
      <td>25</td>
      <td class="rechts hauptlink">€15.00m</td>
    </tr>
    <tr class="odd">
      <td class="hauptlink"><a href="/player/3">N'Golo Kanté</a></td>
      <td><img class="flaggenrahmen" title="France" /></td>
      <td>24</td>
      <td class="rechts hauptlink">€8.00m</td>
    </tr>
  </tbody>
</table>
</body></html>
"""


class TestParseSquadTable:
    def _soup(self):
        return BeautifulSoup(_TM_SQUAD_HTML, "lxml")

    def test_returns_three_players(self):
        players = _parse_squad_table(self._soup())
        assert len(players) == 3

    def test_player_names(self):
        players = _parse_squad_table(self._soup())
        names = [p["name"] for p in players]
        assert "Jamie Vardy" in names
        assert "Riyad Mahrez" in names

    def test_player_values(self):
        players = _parse_squad_table(self._soup())
        mahrez = next(p for p in players if p["name"] == "Riyad Mahrez")
        assert mahrez["value_eur"] == 15_000_000

    def test_player_ages(self):
        players = _parse_squad_table(self._soup())
        vardy = next(p for p in players if p["name"] == "Jamie Vardy")
        assert vardy["age"] == 29

    def test_player_nationality(self):
        players = _parse_squad_table(self._soup())
        mahrez = next(p for p in players if p["name"] == "Riyad Mahrez")
        assert mahrez["nationality"] == "Algeria"

    def test_empty_table_returns_empty_list(self):
        soup = BeautifulSoup("<html><body></body></html>", "lxml")
        assert _parse_squad_table(soup) == []


# ─────────────────────────────────────────────────────────────────────────────
# fetch_squad_value — cache integration
# ─────────────────────────────────────────────────────────────────────────────

class TestFetchSquadValueCache:
    def test_loads_from_json_cache(self, tmp_path):
        cached = {
            "team_name": "Leicester City",
            "season": "2015",
            "squad_market_value_eur": 76_200_000,
            "avg_player_value_eur": 3_600_000,
            "squad_size": 21,
            "avg_age": 26.3,
            "foreign_players": 14,
            "top_players": [{"name": "Mahrez", "value_eur": 15_000_000, "nationality": "Algeria"}],
            "club_id": "1003",
            "squad_url": "https://www.transfermarkt.com/...",
        }
        cache_file = tmp_path / "leicester_city_2015_squad_value.json"
        with cache_file.open("w") as f:
            json.dump(cached, f)

        result = fetch_squad_value("Leicester City", "2015", data_dir=tmp_path)
        assert result["squad_market_value_eur"] == 76_200_000
        assert result["squad_size"] == 21
        assert result["top_players"][0]["name"] == "Mahrez"

    def test_saves_json_and_parquet_on_successful_scrape(self, tmp_path):
        # Patch _search_club and _fetch_html to return synthetic data
        with patch("src.scraping.transfermarkt_scraper._search_club") as mock_search, \
             patch("src.scraping.transfermarkt_scraper._fetch_html") as mock_html:

            mock_search.return_value = ("1003", "leicester-city")
            mock_html.return_value = _TM_SQUAD_HTML

            result = fetch_squad_value("Leicester City", "2015", data_dir=tmp_path)

        assert result["squad_size"] == 3
        assert result["squad_market_value_eur"] == 33_000_000  # 10+15+8 m
        assert result["avg_age"] == pytest.approx(26.0, abs=0.1)

        # Both cache files should have been created
        json_cache = tmp_path / "leicester_city_2015_squad_value.json"
        parquet_cache = tmp_path / "leicester_city_2015_squad_value.parquet"
        assert json_cache.exists()
        assert parquet_cache.exists()

    def test_returns_none_values_when_club_not_found(self, tmp_path):
        with patch("src.scraping.transfermarkt_scraper._search_club") as mock_search:
            mock_search.return_value = (None, None)
            result = fetch_squad_value("Nonexistent FC", "2022", data_dir=tmp_path)

        assert result["squad_market_value_eur"] is None
        assert result["squad_size"] is None
        assert result["top_players"] == []

    def test_top_players_sorted_by_value(self, tmp_path):
        with patch("src.scraping.transfermarkt_scraper._search_club") as mock_search, \
             patch("src.scraping.transfermarkt_scraper._fetch_html") as mock_html:

            mock_search.return_value = ("1003", "leicester-city")
            mock_html.return_value = _TM_SQUAD_HTML

            result = fetch_squad_value("Leicester City", "2015", data_dir=tmp_path)

        top = result["top_players"]
        assert len(top) == 3
        # Should be sorted highest value first
        assert top[0]["name"] == "Riyad Mahrez"
        assert top[0]["value_eur"] == 15_000_000


# ─────────────────────────────────────────────────────────────────────────────
# TransfermarktScraper — class cache path compatibility
# ─────────────────────────────────────────────────────────────────────────────

class TestTransfermarktScraper:
    def test_cache_path_format(self, tmp_path):
        scraper = TransfermarktScraper(data_dir=tmp_path)
        path = scraper._cache_path("Morocco", "2022", "squad_value")
        assert "morocco" in path.name
        assert "2022" in path.name

    def test_loads_from_parquet_cache(self, tmp_path):
        scraper = TransfermarktScraper(data_dir=tmp_path)
        dummy_df = pd.DataFrame([{
            "team_name": "Morocco",
            "season": "2022",
            "squad_market_value_eur": 45_000_000,
            "top_players_json": "[]",
        }])
        parquet_path = tmp_path / "morocco_2022_squad_value.parquet"
        dummy_df.to_parquet(parquet_path, index=False)

        result = scraper.get_squad_value("Morocco", "FIFA World Cup", "2022")
        assert result["squad_market_value_eur"].iloc[0] == 45_000_000

