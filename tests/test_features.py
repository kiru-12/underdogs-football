"""
test_features.py — Unit tests for the feature engineering modules.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.structural import build_structural_features
from src.features.tactical import build_tactical_features, _formation_consistency
from src.features.cohesion import (
    build_cohesion_features,
    _simpsons_diversity_index,
    _core_xi_continuity,
)
from src.features.contextual import build_contextual_features, _fixture_difficulty


class TestStructuralFeatures:

    def _make_df(self):
        return pd.DataFrame([{
            "squad_market_value_eur": 100_000_000,
            "league_median_value_eur": 200_000_000,
            "league_wage_bill_eur": 80_000_000,
            "transfer_spend_net_eur": -5_000_000,
            "squad_size": 25,
            "competition_key": "PL_2015",
        }])

    def test_underdog_ratio_computed(self):
        df = build_structural_features(self._make_df())
        assert "squad_value_vs_league_avg" in df.columns
        assert df["squad_value_vs_league_avg"].iloc[0] == pytest.approx(0.5)

    def test_no_zero_division(self):
        df = self._make_df()
        df["league_median_value_eur"] = 0
        result = build_structural_features(df)
        assert np.isnan(result["squad_value_vs_league_avg"].iloc[0])


class TestTacticalFeatures:

    def test_formation_consistency_single(self):
        # Same formation every match → score = 1.0
        assert _formation_consistency(["4-4-2"] * 10) == pytest.approx(1.0)

    def test_formation_consistency_mixed(self):
        formations = ["4-4-2"] * 6 + ["4-3-3"] * 4
        score = _formation_consistency(formations)
        assert score == pytest.approx(0.6)

    def test_formation_consistency_nan(self):
        assert np.isnan(_formation_consistency(None))
        assert np.isnan(_formation_consistency(float("nan")))


class TestCohesionFeatures:

    def test_simpsons_index_uniform(self):
        # All same nationality → index = 0 (no diversity)
        idx = _simpsons_diversity_index(["England"] * 11)
        assert idx == pytest.approx(0.0)

    def test_simpsons_index_all_different(self):
        # All different nationalities → index close to 1
        nationalities = [f"Country_{i}" for i in range(11)]
        idx = _simpsons_diversity_index(nationalities)
        assert idx > 0.9

    def test_core_xi_continuity_identical(self):
        xis = [frozenset([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])] * 10
        assert _core_xi_continuity(xis) == pytest.approx(1.0)

    def test_core_xi_continuity_all_different(self):
        xis = [frozenset(range(i, i + 11)) for i in range(10)]
        assert _core_xi_continuity(xis) == pytest.approx(0.1)


class TestContextualFeatures:

    def test_fixture_difficulty_normalisation(self):
        # ELO equal to max → index = 1.0
        assert _fixture_difficulty([2200.0], 1200.0, 2200.0) == pytest.approx(1.0)
        # ELO equal to min → index = 0.0
        assert _fixture_difficulty([1200.0], 1200.0, 2200.0) == pytest.approx(0.0)

    def test_fixture_difficulty_empty(self):
        assert np.isnan(_fixture_difficulty([], 1200.0, 2200.0))
