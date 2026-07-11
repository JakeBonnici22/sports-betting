"""
Tests for src/execution/paper_trader.py
Covers: determine_result, odds_still_valid, calculate_stake.
No DB required — uses only pure logic functions.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.execution.paper_trader import (
    determine_result,
    odds_still_valid,
    calculate_stake,
    ODDS_SLIP_TOLERANCE,
    MAX_SINGLE_STAKE_PCT,
    MIN_SINGLE_STAKE_PCT,
)


# ── determine_result ──────────────────────────────────────────────────────────

class TestDetermineResultTennis:
    def _bet(self, selection, winner):
        return {
            "sport": "tennis", "selection": selection, "winner": winner,
            "home_team": None, "away_team": None,
            "home_score": None, "away_score": None,
        }

    def test_player_wins(self):
        bet = self._bet("Djokovic", "Novak Djokovic")
        assert determine_result(bet) == "won"

    def test_player_loses(self):
        bet = self._bet("Djokovic", "Rafael Nadal")
        assert determine_result(bet) == "lost"

    def test_partial_name_match(self):
        bet = self._bet("Alcaraz", "Carlos Alcaraz")
        assert determine_result(bet) == "won"

    def test_empty_winner_returns_none(self):
        bet = self._bet("Djokovic", "")
        assert determine_result(bet) is None

    def test_none_winner_returns_none(self):
        bet = self._bet("Djokovic", None)
        assert determine_result(bet) is None


class TestDetermineResultSoccer:
    def _bet(self, selection, home, away, home_score, away_score):
        return {
            "sport": "soccer", "selection": selection,
            "home_team": home, "away_team": away,
            "home_score": home_score, "away_score": away_score,
            "winner": None, "player1": None, "player2": None,
        }

    def test_home_win(self):
        bet = self._bet("Arsenal", "Arsenal", "Chelsea", 2, 1)
        assert determine_result(bet) == "won"

    def test_home_loss(self):
        bet = self._bet("Arsenal", "Arsenal", "Chelsea", 1, 2)
        assert determine_result(bet) == "lost"

    def test_away_win(self):
        bet = self._bet("Chelsea", "Arsenal", "Chelsea", 0, 1)
        assert determine_result(bet) == "won"

    def test_away_loss(self):
        bet = self._bet("Chelsea", "Arsenal", "Chelsea", 2, 0)
        assert determine_result(bet) == "lost"

    def test_draw_correct(self):
        bet = self._bet("Draw", "Arsenal", "Chelsea", 1, 1)
        assert determine_result(bet) == "won"

    def test_draw_wrong(self):
        bet = self._bet("Draw", "Arsenal", "Chelsea", 2, 1)
        assert determine_result(bet) == "lost"

    def test_missing_scores_returns_none(self):
        bet = self._bet("Arsenal", "Arsenal", "Chelsea", None, None)
        assert determine_result(bet) is None

    def test_unrecognised_selection_returns_none(self):
        bet = self._bet("Barcelona", "Arsenal", "Chelsea", 2, 1)
        assert determine_result(bet) is None

    def test_partial_team_name_match_home(self):
        # Matching uses substring: "manchester" in "man city" fails; abbreviations are not supported
        bet = self._bet("Man City", "Manchester City", "Liverpool", 3, 0)
        assert determine_result(bet) is None  # abbreviation ≠ full name substring

    def test_full_name_substring_match_home(self):
        # "Manchester" is in "Manchester City", and "Manchester City" contains "Manchester"
        bet = self._bet("Manchester", "Manchester City", "Liverpool", 3, 0)
        assert determine_result(bet) == "won"

    def test_partial_team_name_match_away(self):
        bet = self._bet("Liver", "Manchester City", "Liverpool", 0, 1)
        assert determine_result(bet) == "won"


# ── odds_still_valid ──────────────────────────────────────────────────────────

class TestOddsStillValid:
    def test_same_odds_valid(self):
        assert odds_still_valid(2.0, 2.0) is True

    def test_odds_improved_valid(self):
        # Better odds for us → always accept
        assert odds_still_valid(2.0, 2.1) is True

    def test_small_drop_within_tolerance(self):
        # 2% drop, tolerance is 5%
        assert odds_still_valid(2.0, 1.96) is True

    def test_large_drop_rejected(self):
        # 10% drop exceeds tolerance
        assert odds_still_valid(2.0, 1.80) is False

    def test_exact_tolerance_boundary(self):
        # slip = (predicted - current) / predicted uses strict < comparison in code
        # At exactly the boundary floating point may cause it to reject — use just inside
        predicted = 2.0
        current = predicted * (1 - ODDS_SLIP_TOLERANCE + 0.001)  # just inside tolerance
        assert odds_still_valid(predicted, current) is True

    def test_zero_current_odds_rejected(self):
        assert odds_still_valid(2.0, 0.0) is False

    def test_negative_current_odds_rejected(self):
        assert odds_still_valid(2.0, -1.0) is False


# ── calculate_stake ───────────────────────────────────────────────────────────

class TestCalculateStake:
    def _bankroll(self, balance=1000.0):
        return {"current_balance": balance}

    def test_recommended_stake_applied(self):
        # 2% of 1000 = 20
        stake = calculate_stake(self._bankroll(1000.0), 0.02)
        assert stake == pytest.approx(20.0)

    def test_stake_capped_at_max(self):
        # recommended 10% but max is MAX_SINGLE_STAKE_PCT (3%)
        stake = calculate_stake(self._bankroll(1000.0), 0.10)
        assert stake == pytest.approx(1000.0 * MAX_SINGLE_STAKE_PCT)

    def test_stake_floored_at_min(self):
        # recommended 0.1% but min is MIN_SINGLE_STAKE_PCT (0.5%)
        stake = calculate_stake(self._bankroll(1000.0), 0.001)
        assert stake == pytest.approx(1000.0 * MIN_SINGLE_STAKE_PCT)

    def test_stake_scales_with_bankroll(self):
        stake_1000 = calculate_stake(self._bankroll(1000.0), 0.02)
        stake_2000 = calculate_stake(self._bankroll(2000.0), 0.02)
        assert stake_2000 == pytest.approx(stake_1000 * 2)
