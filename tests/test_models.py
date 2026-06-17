"""
test_models.py — Unit tests for the ML modelling modules.
"""

import numpy as np
import pandas as pd
import pytest

from config import ALL_FEATURE_COLS
from src.models.clustering import UnderdogClusterer
from src.models.classification import UnderdogClassifier


def _make_feature_df(n: int = 30, seed: int = 42) -> pd.DataFrame:
    """Generate a random feature DataFrame with all required columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.standard_normal((n, len(ALL_FEATURE_COLS))),
        columns=ALL_FEATURE_COLS,
    )


def _make_labels(n: int = 30, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    # Imbalanced: ~10% positive class
    labels = (rng.random(n) < 0.1).astype(int)
    # Ensure at least one positive example
    labels[0] = 1
    return pd.Series(labels)


class TestUnderdogClusterer:

    def test_fit_produces_labels(self):
        df = _make_feature_df(20)
        clusterer = UnderdogClusterer()
        clusterer.fit(df)
        assert clusterer.labels_ is not None
        assert len(clusterer.labels_) == 20

    def test_labels_in_valid_range(self):
        df = _make_feature_df(20)
        clusterer = UnderdogClusterer()
        clusterer.fit(df)
        n_clusters = len(set(clusterer.labels_))
        assert 1 < n_clusters <= 20

    def test_fit_returns_self(self):
        df = _make_feature_df(20)
        clusterer = UnderdogClusterer()
        result = clusterer.fit(df)
        assert result is clusterer

    def test_save_load_roundtrip(self, tmp_path):
        df = _make_feature_df(20)
        clusterer = UnderdogClusterer()
        clusterer.fit(df)
        path = clusterer.save(tmp_path / "clusterer.joblib")
        loaded = UnderdogClusterer.load(path)
        assert loaded.labels_ is not None
        np.testing.assert_array_equal(loaded.labels_, clusterer.labels_)


class TestUnderdogClassifier:

    def test_fit_and_predict(self):
        X = _make_feature_df(30)
        y = _make_labels(30)
        clf = UnderdogClassifier()
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.shape == (30,)
        assert set(preds).issubset({0, 1})

    def test_predict_proba_shape(self):
        X = _make_feature_df(30)
        y = _make_labels(30)
        clf = UnderdogClassifier()
        clf.fit(X, y)
        probas = clf.predict_proba(X)
        assert probas.shape == (30, 2)
        assert (probas >= 0).all() and (probas <= 1).all()

    def test_unfitted_raises(self):
        clf = UnderdogClassifier()
        X = _make_feature_df(10)
        with pytest.raises(RuntimeError, match="fit()"):
            clf.predict(X)

    def test_feature_importances_set_after_fit(self):
        X = _make_feature_df(30)
        y = _make_labels(30)
        clf = UnderdogClassifier(model="xgboost")
        clf.fit(X, y)
        assert clf.feature_importances_ is not None
        assert len(clf.feature_importances_) == len(ALL_FEATURE_COLS)

    def test_random_forest_variant(self):
        X = _make_feature_df(30)
        y = _make_labels(30)
        clf = UnderdogClassifier(model="random_forest")
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.shape == (30,)

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            UnderdogClassifier(model="svm_does_not_exist")
