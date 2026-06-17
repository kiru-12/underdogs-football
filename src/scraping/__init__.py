# src/scraping/__init__.py
from .fbref_scraper import FBrefScraper, fetch_fbref_team_stats
from .transfermarkt_scraper import TransfermarktScraper, fetch_squad_value

__all__ = [
    "FBrefScraper",
    "fetch_fbref_team_stats",
    "TransfermarktScraper",
    "fetch_squad_value",
]
