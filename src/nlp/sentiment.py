"""
sentiment.py — NLP sentiment analysis on football news articles.

Uses a HuggingFace DistilBERT model fine-tuned on SST-2 to score
the sentiment of news headlines and article snippets for each case
study team. Produces a "belief momentum" curve showing how public and
media perception evolved over the course of a tournament or season.

Data sources
------------
  - GDELT (free, covers from 2015 onwards with decent global coverage)
  - NewsAPI (requires free API key; limited to ~1 month historical)
  - Cached JSON files in data/raw/nlp/

Usage
-----
    analyser = SentimentAnalyser()
    articles = analyser.load_articles("Leicester City", "2015-16")
    timeline = analyser.get_sentiment_timeline(articles)
    fig = analyser.plot_timeline(timeline, team_name="Leicester City")
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import MODEL_PARAMS, PATHS

logger = logging.getLogger(__name__)

_NLP_PARAMS = MODEL_PARAMS["nlp"]


class SentimentAnalyser:
    """Sentiment analysis pipeline for football news articles."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or PATHS["raw"] / "nlp"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline = None  # lazy-loaded to avoid slow import at startup

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_articles(self, team: str, season: str) -> pd.DataFrame:
        """Load cached articles for *team* / *season* from data/raw/nlp/.

        Expected JSON structure: list of objects with keys:
          - title      (str)
          - description (str, optional)
          - publishedAt (ISO 8601 datetime string)
          - source     (str)

        Parameters
        ----------
        team:
            Team name matching the filename convention.
        season:
            Season string, e.g. "2015-16".

        Returns
        -------
        pd.DataFrame with columns: title, description, published_at, source
        """
        cache = self._article_cache_path(team, season)
        if not cache.exists():
            raise FileNotFoundError(
                f"No article cache found at {cache}. "
                "Run the GDELT / NewsAPI collection script first."
            )

        with cache.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        df = pd.DataFrame(raw)
        df["published_at"] = pd.to_datetime(df["publishedAt"], utc=True, errors="coerce")
        df = df.dropna(subset=["published_at"])
        df["text"] = df["title"].fillna("") + " " + df.get("description", pd.Series("", index=df.index)).fillna("")
        df["text"] = df["text"].str.strip()
        logger.info("Loaded %d articles for %s %s.", len(df), team, season)
        return df[["title", "description", "published_at", "source", "text"]]

    def save_articles(self, articles: list[dict], team: str, season: str) -> Path:
        """Save a list of article dicts to the cache."""
        cache = self._article_cache_path(team, season)
        with cache.open("w", encoding="utf-8") as f:
            json.dump(articles, f, ensure_ascii=False, indent=2)
        logger.info("Saved %d articles to %s", len(articles), cache)
        return cache

    # ------------------------------------------------------------------
    # Sentiment scoring
    # ------------------------------------------------------------------

    def score_articles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply sentiment model to the 'text' column of *df*.

        Adds columns: sentiment_label ("POSITIVE"/"NEGATIVE"), sentiment_score (0-1).
        Converts to a signed score in [-1, +1] stored in 'sentiment_signed'.

        Parameters
        ----------
        df:
            DataFrame returned by load_articles() (must have 'text' column).
        """
        pipeline = self._get_pipeline()
        texts = df["text"].tolist()
        batch_size = _NLP_PARAMS["batch_size"]
        max_len = _NLP_PARAMS["max_length"]

        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            # Truncate manually to avoid tokeniser warnings
            batch = [t[:max_len * 4] for t in batch]
            results.extend(pipeline(batch, truncation=True, max_length=max_len))

        df = df.copy()
        df["sentiment_label"] = [r["label"] for r in results]
        df["sentiment_score"] = [r["score"] for r in results]
        df["sentiment_signed"] = df.apply(
            lambda row: row["sentiment_score"] if row["sentiment_label"] == "POSITIVE"
            else -row["sentiment_score"],
            axis=1,
        )
        logger.info("Scored sentiment for %d articles.", len(df))
        return df

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def get_sentiment_timeline(
        self,
        df: pd.DataFrame,
        freq: str = "7D",
    ) -> pd.DataFrame:
        """Aggregate sentiment scores into a rolling time series.

        Parameters
        ----------
        df:
            DataFrame with 'published_at' and 'sentiment_signed' columns.
        freq:
            Resample frequency (default "7D" = weekly).

        Returns
        -------
        pd.DataFrame with columns: date, mean_sentiment, article_count.
        """
        ts = (
            df.set_index("published_at")["sentiment_signed"]
            .resample(freq)
            .agg(mean_sentiment="mean", article_count="count")
            .reset_index()
            .rename(columns={"published_at": "date"})
        )
        return ts

    def plot_timeline(
        self,
        timeline: pd.DataFrame,
        team_name: str,
        competition_start: Optional[str] = None,
        competition_end: Optional[str] = None,
    ) -> go.Figure:
        """Plot the sentiment timeline with optional competition window annotation.

        Parameters
        ----------
        timeline:
            Output of get_sentiment_timeline().
        team_name:
            Used in chart title.
        competition_start / competition_end:
            ISO date strings to shade the competition period.
        """
        fig = go.Figure()

        # Sentiment line
        fig.add_trace(
            go.Scatter(
                x=timeline["date"],
                y=timeline["mean_sentiment"],
                mode="lines+markers",
                name="Mean sentiment",
                line=dict(color="#2196F3", width=2),
                fill="tozeroy",
                fillcolor="rgba(33,150,243,0.1)",
            )
        )

        # Article volume bar (secondary axis)
        fig.add_trace(
            go.Bar(
                x=timeline["date"],
                y=timeline["article_count"],
                name="Article count",
                yaxis="y2",
                marker_color="rgba(255,193,7,0.35)",
                showlegend=True,
            )
        )

        # Shade the competition window if provided
        if competition_start:
            fig.add_vrect(
                x0=competition_start,
                x1=competition_end or competition_start,
                fillcolor="rgba(76,175,80,0.12)",
                line_width=1,
                line_color="rgba(76,175,80,0.6)",
                annotation_text="Competition",
                annotation_position="top left",
            )

        fig.update_layout(
            title=f"Media Sentiment — {team_name}",
            xaxis=dict(title="Date"),
            yaxis=dict(
                title="Mean Sentiment Score",
                range=[-1.05, 1.05],
                zeroline=True,
                zerolinecolor="rgba(255,255,255,0.3)",
            ),
            yaxis2=dict(
                title="Article Count",
                overlaying="y",
                side="right",
                showgrid=False,
            ),
            template="plotly_dark",
            legend=dict(orientation="h", y=-0.2),
            margin=dict(l=10, r=10, t=45, b=10),
            height=350,
        )
        return fig

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _get_pipeline(self):
        """Lazy-load the HuggingFace DistilBERT sentiment pipeline."""
        if self._pipeline is None:
            try:
                from transformers import pipeline as hf_pipeline
            except ImportError as exc:
                raise ImportError(
                    "transformers is required for SentimentAnalyser.score_articles(). "
                    "Install with: pip install transformers torch"
                ) from exc
            model_name = _NLP_PARAMS.get(
                "model_name", "distilbert-base-uncased-finetuned-sst-2-english"
            )
            logger.info("Loading HuggingFace pipeline: %s", model_name)
            self._pipeline = hf_pipeline(
                "sentiment-analysis",
                model=model_name,
                tokenizer=model_name,
            )
        return self._pipeline

    def _article_cache_path(self, team: str, season: str) -> Path:
        """Return the JSON cache path for a team/season pair."""
        slug = f"{team.lower().replace(' ', '_')}_{season}.json"
        return self.data_dir / slug

        # Article count bar (secondary y-axis)
        fig.add_trace(
            go.Bar(
                x=timeline["date"],
                y=timeline["article_count"],
                name="Article count",
                marker_color="rgba(180,180,180,0.4)",
                yaxis="y2",
            )
        )

        # Shade competition window
        if competition_start and competition_end:
            fig.add_vrect(
                x0=competition_start,
                x1=competition_end,
                fillcolor="rgba(255,165,0,0.15)",
                layer="below",
                line_width=0,
                annotation_text="Competition window",
                annotation_position="top left",
            )

        fig.add_hline(y=0, line_dash="dash", line_color="grey", opacity=0.5)

        fig.update_layout(
            title=f"Media Sentiment Timeline — {team_name}",
            xaxis_title="Date",
            yaxis=dict(title="Mean Sentiment (−1 to +1)", range=[-1, 1]),
            yaxis2=dict(title="Article Count", overlaying="y", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_white",
        )
        return fig

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_pipeline(self):
        """Lazy-load the HuggingFace sentiment pipeline."""
        if self._pipeline is None:
            from transformers import pipeline as hf_pipeline

            model_name = _NLP_PARAMS["sentiment_model"]
            logger.info("Loading HuggingFace model: %s", model_name)
            self._pipeline = hf_pipeline(
                "sentiment-analysis",
                model=model_name,
                device=-1,  # CPU; set to 0 for GPU
            )
        return self._pipeline

    def _article_cache_path(self, team: str, season: str) -> Path:
        safe_name = team.lower().replace(" ", "_")
        safe_season = season.replace("/", "-")
        return self.data_dir / f"{safe_name}_{safe_season}_articles.json"
