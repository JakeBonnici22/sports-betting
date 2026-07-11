"""
Tests for src/models/features.py
Covers: EloRating system, build_soccer_features, build_tennis_features.
No DB required — uses in-memory DataFrames.
"""

import pytest
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.features import EloRating, build_soccer_features, build_tennis_features


# ── EloRating ─────────────────────────────────────────────────────────────────

class TestEloRating:
    def test_default_rating(self):
        elo = EloRating()
        assert elo.get("Unknown Player") == 1500

    def test_custom_base(self):
        elo = EloRating(base=1000)
        assert elo.get("Anyone") == 1000

    def test_winner_gains_rating(self):
        elo = EloRating()
        elo.update("Alice", "Bob")
        assert elo.get("Alice") > 1500

    def test_loser_loses_rating(self):
        elo = EloRating()
        elo.update("Alice", "Bob")
        assert elo.get("Bob") < 1500

    def test_rating_sum_conserved(self):
        elo = EloRating()
        before = elo.get("Alice") + elo.get("Bob")
        elo.update("Alice", "Bob")
        after = elo.get("Alice") + elo.get("Bob")
        assert after == pytest.approx(before, abs=0.01)

    def test_favourite_has_higher_win_prob(self):
        elo = EloRating()
        # After 5 wins, Alice should have higher win prob vs Bob
        for _ in range(5):
            elo.update("Alice", "Bob")
        assert elo.win_prob("Alice", "Bob") > 0.5

    def test_even_match_prob_near_50(self):
        elo = EloRating()
        prob = elo.win_prob("A", "B")
        assert prob == pytest.approx(0.5, abs=0.001)

    def test_expected_prob_sum_to_one(self):
        elo = EloRating()
        elo.update("Alice", "Bob")
        elo.update("Alice", "Bob")
        p_alice = elo.win_prob("Alice", "Bob")
        p_bob = elo.win_prob("Bob", "Alice")
        assert p_alice + p_bob == pytest.approx(1.0, abs=0.001)


# ── build_soccer_features ─────────────────────────────────────────────────────

def _make_soccer_df(n=20):
    """Minimal synthetic soccer match history."""
    base_date = datetime(2024, 1, 1)
    rows = []
    teams = ["Arsenal", "Chelsea", "Liverpool", "ManCity"]
    for i in range(n):
        home = teams[i % len(teams)]
        away = teams[(i + 1) % len(teams)]
        rows.append({
            "match_id": f"match_{i}",
            "home_team": home,
            "away_team": away,
            "home_score": (i % 3),
            "away_score": ((i + 1) % 3),
            "match_date": base_date + timedelta(days=i),
            "league": "EPL",
        })
    return pd.DataFrame(rows)


class TestBuildSoccerFeatures:
    def test_returns_dataframe(self):
        df = _make_soccer_df()
        result = build_soccer_features(df)
        assert isinstance(result, pd.DataFrame)

    def test_row_count_matches_input(self):
        df = _make_soccer_df(20)
        result = build_soccer_features(df)
        assert len(result) == 20

    def test_has_required_columns(self):
        df = _make_soccer_df()
        result = build_soccer_features(df)
        required = ["home_elo", "away_elo", "elo_diff", "home_win_rate",
                    "away_win_rate", "target", "match_id"]
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_target_values_are_valid(self):
        df = _make_soccer_df()
        result = build_soccer_features(df)
        assert set(result["target"].unique()).issubset({0, 1, 2})

    def test_elo_diff_consistent(self):
        df = _make_soccer_df()
        result = build_soccer_features(df)
        assert (result["elo_diff"] == result["home_elo"] - result["away_elo"]).all()

    def test_win_rates_in_range(self):
        df = _make_soccer_df(30)
        result = build_soccer_features(df)
        assert (result["home_win_rate"] >= 0).all()
        assert (result["home_win_rate"] <= 1).all()
        assert (result["away_win_rate"] >= 0).all()
        assert (result["away_win_rate"] <= 1).all()


# ── build_tennis_features ─────────────────────────────────────────────────────

def _make_tennis_df(n=30):
    """Minimal synthetic tennis match history."""
    base_date = datetime(2024, 1, 1)
    players = ["Djokovic", "Nadal", "Federer", "Alcaraz", "Sinner"]
    rows = []
    for i in range(n):
        p1 = players[i % len(players)]
        p2 = players[(i + 2) % len(players)]
        if p1 == p2:
            p2 = players[(i + 1) % len(players)]
        rows.append({
            "match_id": f"atp_{i}",
            "player1": p1,
            "player2": p2,
            "league": ["Hard", "Clay", "Grass"][i % 3],
            "match_date": base_date + timedelta(days=i),
            "winner": p1,
        })
    return pd.DataFrame(rows)


class TestBuildTennisFeatures:
    def test_returns_dataframe(self):
        df = _make_tennis_df()
        result = build_tennis_features(df)
        assert isinstance(result, pd.DataFrame)

    def test_row_count_matches_input(self):
        df = _make_tennis_df(30)
        result = build_tennis_features(df)
        assert len(result) == 30

    def test_has_required_columns(self):
        df = _make_tennis_df()
        result = build_tennis_features(df)
        required = ["p1_elo", "p2_elo", "elo_diff", "p1_winrate",
                    "p2_winrate", "target", "match_id"]
        for col in required:
            assert col in result.columns, f"Missing column: {col}"

    def test_target_always_one(self):
        # ATP data has winner as p1 always
        df = _make_tennis_df()
        result = build_tennis_features(df)
        assert (result["target"] == 1).all()

    def test_elo_diff_consistent(self):
        df = _make_tennis_df()
        result = build_tennis_features(df)
        assert (result["elo_diff"] == result["p1_elo"] - result["p2_elo"]).all()

    def test_win_rates_in_range(self):
        df = _make_tennis_df(30)
        result = build_tennis_features(df)
        assert (result["p1_winrate"] >= 0).all()
        assert (result["p1_winrate"] <= 1).all()
