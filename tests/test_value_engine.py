"""
Tests for src/strategy/value_engine.py
Covers: edge calculation, Kelly staking, confidence labels, vig removal.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.strategy.value_engine import (
    implied_prob,
    remove_vig,
    compute_edge,
    kelly_stake,
    confidence_label,
    MIN_VALUE_EDGE,
    MAX_STAKE_PCT,
    KELLY_FRACTION,
)


# ── implied_prob ───────────────────────────────────────────────────────────────

class TestImpliedProb:
    def test_even_money(self):
        assert implied_prob(2.0) == pytest.approx(0.5)

    def test_heavy_favourite(self):
        assert implied_prob(1.25) == pytest.approx(0.8)

    def test_long_shot(self):
        assert implied_prob(5.0) == pytest.approx(0.2)

    def test_zero_odds_returns_zero(self):
        assert implied_prob(0.0) == 0.0

    def test_negative_odds_returns_zero(self):
        assert implied_prob(-1.0) == 0.0


# ── remove_vig ────────────────────────────────────────────────────────────────

class TestRemoveVig:
    def test_balanced_market_unchanged(self):
        # Already summing to 1.0 — no change
        probs = [0.5, 0.5]
        result = remove_vig(probs)
        assert sum(result) == pytest.approx(1.0)
        assert result[0] == pytest.approx(0.5)

    def test_overround_removed(self):
        # Raw implied probs sum to 1.1 (10% overround)
        probs = [0.55, 0.55]
        result = remove_vig(probs)
        assert sum(result) == pytest.approx(1.0)
        assert result[0] == pytest.approx(0.5)

    def test_three_way_market(self):
        # h2h: home 2.0, draw 3.5, away 4.0 → overround
        raw = [implied_prob(2.0), implied_prob(3.5), implied_prob(4.0)]
        result = remove_vig(raw)
        assert sum(result) == pytest.approx(1.0)
        assert all(r > 0 for r in result)

    def test_empty_list_returned_unchanged(self):
        assert remove_vig([]) == []

    def test_zero_sum_returned_unchanged(self):
        result = remove_vig([0.0, 0.0])
        assert result == [0.0, 0.0]


# ── compute_edge ──────────────────────────────────────────────────────────────

class TestComputeEdge:
    def test_positive_edge(self):
        assert compute_edge(0.60, 0.50) == pytest.approx(0.10)

    def test_negative_edge(self):
        assert compute_edge(0.40, 0.50) == pytest.approx(-0.10)

    def test_zero_edge(self):
        assert compute_edge(0.50, 0.50) == pytest.approx(0.0)


# ── kelly_stake ───────────────────────────────────────────────────────────────

class TestKellyStake:
    def test_positive_ev_returns_positive_stake(self):
        # Model: 60% win, odds 2.0 → full kelly = 0.20, fractional = 0.05
        stake = kelly_stake(0.60, 2.0)
        assert stake > 0

    def test_negative_ev_returns_zero(self):
        # Model: 40% win, odds 2.0 → negative EV
        stake = kelly_stake(0.40, 2.0)
        assert stake == 0.0

    def test_capped_at_max_stake(self):
        # Extreme edge should be capped at MAX_STAKE_PCT
        stake = kelly_stake(0.99, 10.0)
        assert stake <= MAX_STAKE_PCT

    def test_zero_odds_returns_zero(self):
        assert kelly_stake(0.70, 0.0) == 0.0

    def test_odds_below_one_returns_zero(self):
        assert kelly_stake(0.70, 0.5) == 0.0

    def test_kelly_fraction_applied(self):
        # Full Kelly for 52% at 2.0 = (1.0*0.52 - 0.48)/1.0 = 0.04
        # Fractional Kelly (25%) = 0.01, which is below MAX_STAKE_PCT (0.03)
        prob, odds = 0.52, 2.0
        b = odds - 1
        full_kelly = (b * prob - (1 - prob)) / b
        expected = full_kelly * KELLY_FRACTION
        assert 0 < expected < MAX_STAKE_PCT  # confirm positive and under cap
        stake = kelly_stake(prob, odds, fraction=KELLY_FRACTION)
        assert stake == pytest.approx(expected, abs=0.001)


# ── confidence_label ──────────────────────────────────────────────────────────

class TestConfidenceLabel:
    def test_high_confidence(self):
        # edge ≥ 0.12 and kelly ≥ 0.02
        assert confidence_label(0.15, 0.025) == "HIGH"

    def test_medium_confidence(self):
        assert confidence_label(0.08, 0.015) == "MEDIUM"

    def test_low_confidence(self):
        assert confidence_label(0.05, 0.005) == "LOW"

    def test_none_below_min_edge(self):
        assert confidence_label(0.02, 0.01) == "NONE"

    def test_high_edge_but_low_kelly_falls_to_low(self):
        # edge ≥ 0.12 but kelly < 0.01 → neither HIGH nor MEDIUM → LOW
        assert confidence_label(0.15, 0.005) == "LOW"

    def test_boundary_high(self):
        assert confidence_label(0.12, 0.02) == "HIGH"

    def test_boundary_medium(self):
        assert confidence_label(0.07, 0.01) == "MEDIUM"

    def test_boundary_low(self):
        assert confidence_label(MIN_VALUE_EDGE, 0.001) == "LOW"
