"""
clustering.py — Discover underdog archetypes via unsupervised clustering.

Pipeline
--------
1. Impute missing values (median strategy)
2. Scale features (StandardScaler)
3. Reduce dimensionality (UMAP → 2D for visualisation)
4. Cluster (K-Means primary, DBSCAN alternative)
5. Evaluate (silhouette score, elbow plot)
6. Interpret clusters (centroid profiles, named archetypes)

Usage
-----
    clusterer = UnderdogClusterer()
    clusterer.fit(feature_df)
    labels = clusterer.labels_
    fig = clusterer.plot_2d(feature_df, labels=feature_df["team"])
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import DBSCAN, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import ALL_FEATURE_COLS, MODEL_PARAMS, PATHS

logger = logging.getLogger(__name__)


class UnderdogClusterer:
    """Fit clustering models to underdog feature vectors and expose results."""

    def __init__(self, feature_cols: Optional[list[str]] = None) -> None:
        self.feature_cols = feature_cols or ALL_FEATURE_COLS
        params = MODEL_PARAMS["clustering"]

        self._imputer = SimpleImputer(strategy="median")
        self._scaler = StandardScaler()
        self._kmeans = KMeans(**params["kmeans"])
        self._dbscan = DBSCAN(**params["dbscan"])

        # UMAP is imported lazily (large optional dependency)
        self._umap_params = params["umap"]

        self.labels_: Optional[np.ndarray] = None
        self.embedding_: Optional[np.ndarray] = None  # 2-D UMAP coords
        self.silhouette_score_: Optional[float] = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, method: str = "kmeans") -> "UnderdogClusterer":
        """Fit the clustering pipeline on *df*.

        Parameters
        ----------
        df:
            Feature DataFrame (must contain self.feature_cols).
        method:
            "kmeans" (default) or "dbscan".

        Returns
        -------
        self
        """
        X = df[self.feature_cols].values
        X = self._imputer.fit_transform(X)
        X_scaled = self._scaler.fit_transform(X)

        if method == "kmeans":
            self.labels_ = self._kmeans.fit_predict(X_scaled)
            if len(set(self.labels_)) > 1:
                self.silhouette_score_ = silhouette_score(X_scaled, self.labels_)
                logger.info("K-Means silhouette score: %.4f", self.silhouette_score_)
        elif method == "dbscan":
            self.labels_ = self._dbscan.fit_predict(X_scaled)
        else:
            raise ValueError(f"Unknown clustering method: {method!r}")

        self._fit_umap(X_scaled)
        self._is_fitted = True
        logger.info(
            "Clustering complete. %d clusters found.", len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        )
        return self

    def elbow_analysis(self, df: pd.DataFrame, max_k: int = 10) -> go.Figure:
        """Plot elbow curve (inertia vs. k) to guide cluster count selection."""
        X = self._imputer.fit_transform(df[self.feature_cols].values)
        X_scaled = self._scaler.fit_transform(X)

        inertias, scores = [], []
        ks = range(2, max_k + 1)
        for k in ks:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_scaled)
            inertias.append(km.inertia_)
            scores.append(silhouette_score(X_scaled, km.labels_))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(ks), y=inertias, mode="lines+markers", name="Inertia"))
        fig.add_trace(
            go.Scatter(x=list(ks), y=scores, mode="lines+markers", name="Silhouette", yaxis="y2")
        )
        fig.update_layout(
            title="K-Means Elbow Analysis",
            xaxis_title="Number of Clusters (k)",
            yaxis_title="Inertia",
            yaxis2=dict(title="Silhouette Score", overlaying="y", side="right"),
        )
        return fig

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def plot_2d(
        self,
        df: pd.DataFrame,
        labels: Optional[pd.Series] = None,
        color_col: Optional[str] = None,
    ) -> go.Figure:
        """Scatter plot of UMAP 2-D embedding coloured by cluster.

        Parameters
        ----------
        df:
            Feature DataFrame used during fit().
        labels:
            Optional series of team names for hover text.
        color_col:
            Column in *df* to use as colour dimension (defaults to cluster label).
        """
        if not self._is_fitted or self.embedding_ is None:
            raise RuntimeError("Call fit() before plot_2d().")

        plot_df = pd.DataFrame(
            {"UMAP-1": self.embedding_[:, 0], "UMAP-2": self.embedding_[:, 1]}
        )
        plot_df["cluster"] = self.labels_.astype(str)
        if labels is not None:
            plot_df["team"] = labels.values

        color = color_col or "cluster"
        hover = "team" if "team" in plot_df.columns else None

        fig = px.scatter(
            plot_df,
            x="UMAP-1",
            y="UMAP-2",
            color=color,
            hover_name=hover,
            title="Underdog Archetypes — UMAP Projection",
        )
        return fig

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        out = path or (PATHS["models"] / "clusterer.joblib")
        joblib.dump(self, out)
        logger.info("Clusterer saved to %s", out)
        return out

    @classmethod
    def load(cls, path: Path) -> "UnderdogClusterer":
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _fit_umap(self, X_scaled: np.ndarray) -> None:
        try:
            from umap import UMAP
            umap_model = UMAP(**self._umap_params)
            self.embedding_ = umap_model.fit_transform(X_scaled)
        except ImportError:
            logger.warning("umap-learn not installed; skipping UMAP embedding.")
            self.embedding_ = None
