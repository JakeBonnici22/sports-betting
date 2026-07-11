"""
Feature engineering: converts raw match/odds data into model-ready features.
Uses Elo ratings, form metrics, H2H, surface stats, and market signals.
"""

import logging
import math
import numpy as np
import pandas as pd
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Optional
import psycopg2

log = logging.getLogger(__name__)

DB_URL = __import__("os").getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")


def get_db():
    return psycopg2.connect(DB_URL)


# ── Elo Rating Engine ──────────────────────────────────────────────────────────

class EloRating:
    """
    Elo rating system with K-factor decay.
    Tennis uses 32, soccer uses 20 (less variance).
    """
    def __init__(self, k=32, base=1500):
        self.k = k
        self.base = base
        self.ratings: dict[str, float] = {}

    def get(self, player: str) -> float:
        return self.ratings.get(player, self.base)

    def expected(self, a: float, b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((b - a) / 400))

    def update(self, winner: str, loser: str, margin: float = 1.0):
        """Update ratings after a match. margin can weight dominant wins."""
        ra, rb = self.get(winner), self.get(loser)
        ea = self.expected(ra, rb)
        k = self.k * min(margin, 2.0)  # cap margin effect
        self.ratings[winner] = ra + k * (1 - ea)
        self.ratings[loser] = rb + k * (0 - (1 - ea))

    def win_prob(self, player_a: str, player_b: str) -> float:
        return self.expected(self.get(player_a), self.get(player_b))


# ── Soccer Feature Engineering ─────────────────────────────────────────────────

def build_soccer_features(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """
    Build rolling features for soccer matches — O(n) using deques.

    New features vs original:
      - Venue-specific form & Elo (home team's home record, away team's away record)
      - Fixture congestion: days since last game, games in last 14 days
      - Opponent quality: average Elo of last 5 opponents
      - Shots-on-target ratio as xG proxy (when available)
      - League encoding + cyclic month features
      - Win/loss streak

    Requires columns: home_team, away_team, home_score, away_score, match_date, league
    Optional columns: home_shots_on_target, away_shots_on_target
    """
    df = df.sort_values("match_date").reset_index(drop=True).copy()
    df["result"] = df.apply(
        lambda r: "home" if r["home_score"] > r["away_score"]
        else ("away" if r["away_score"] > r["home_score"] else "draw"), axis=1
    )

    # ── Elo engines ──────────────────────────────────────────────────────────
    elo       = EloRating(k=20)   # overall
    elo_home  = EloRating(k=20)   # home team playing at home
    elo_away  = EloRating(k=20)   # away team playing away

    # ── Per-team deques (updated AFTER feature extraction each row) ───────────
    # Entry format: (won: bool, drew: bool, goals_for, goals_against, sot_self, sot_total)
    all_results  = defaultdict(lambda: deque(maxlen=lookback))
    home_results = defaultdict(lambda: deque(maxlen=lookback))   # only home-venue games
    away_results = defaultdict(lambda: deque(maxlen=lookback))   # only away-venue games
    all_dates    = defaultdict(lambda: deque(maxlen=20))          # all dates, for 14d window
    home_dates   = defaultdict(lambda: deque(maxlen=lookback))
    away_dates   = defaultdict(lambda: deque(maxlen=lookback))
    opp_elos     = defaultdict(lambda: deque(maxlen=5))           # opponent Elo quality
    # H2H: key = frozenset({home, away}), value = deque of booleans (True = first-arg team won)
    h2h_store    = defaultdict(lambda: deque(maxlen=10))

    # ── Additional stat deques (shots, corners, cards) ────────────────────────
    # Entry: (stat_for, stat_against) — avoids changing existing tuple structure
    shots_for   = defaultdict(lambda: deque(maxlen=lookback))   # (home_shots,)
    corners_for = defaultdict(lambda: deque(maxlen=lookback))   # (home_corners,)
    yellows_for = defaultdict(lambda: deque(maxlen=lookback))   # (home_yellows,)
    reds_for    = defaultdict(lambda: deque(maxlen=lookback))   # (home_reds,)
    # H2H stat deques: total shots, corner diff (home-away), total cards
    h2h_shots_store   = defaultdict(lambda: deque(maxlen=10))   # total shots in match
    h2h_corners_store = defaultdict(lambda: deque(maxlen=10))   # home_corners - away_corners
    h2h_cards_store   = defaultdict(lambda: deque(maxlen=10))   # total cards in match

    # ── League encoder ────────────────────────────────────────────────────────
    league_encoder: dict[str, int] = {}

    def get_league_enc(league: str) -> int:
        if league not in league_encoder:
            league_encoder[league] = len(league_encoder)
        return league_encoder[league]

    # ── Helper functions ──────────────────────────────────────────────────────

    def deque_form(deq):
        """Returns (win_rate, draw_rate, goals_for_avg, goals_against_avg) from entries."""
        if not deq:
            return 0.0, 0.0, 0.0, 0.0
        wins = draws = gf = ga = 0
        for won, drew, g_for, g_ag, _, _ in deq:
            wins += won; draws += drew; gf += g_for; ga += g_ag
        n = len(deq)
        return wins / n, draws / n, gf / n, ga / n

    def deque_streak(deq):
        """Count consecutive wins from the tail (most recent end)."""
        streak = 0
        for entry in reversed(deq):
            if entry[0]:  # won
                streak += 1
            else:
                break
        return streak

    def sot_ratio(deq):
        """Average (sot_self / sot_total) over deque entries where sot_total is valid."""
        valid = [(e[4], e[5]) for e in deq if e[5] is not None and e[5] > 0]
        if not valid:
            return 0.5
        return sum(s / t for s, t in valid) / len(valid)

    def avg_stat(deq) -> float:
        """Average a single-value deque (shots / corners / cards per team)."""
        if not deq:
            return 0.0
        return sum(deq) / len(deq)

    def avg_h2h_stat(deq) -> float:
        """Average a H2H stat deque."""
        if not deq:
            return 0.0
        return sum(deq) / len(deq)

    def days_since_last(date_deq, current_dt) -> float:
        if not date_deq:
            return -1.0   # sentinel: no prior game recorded
        return (current_dt - date_deq[-1]).days

    def games_in_14d(date_deq, current_dt) -> int:
        cutoff = current_dt - timedelta(days=14)
        return sum(1 for d in date_deq if d >= cutoff)

    def avg_opp_elo(opp_deq) -> float:
        if not opp_deq:
            return 1500.0
        return sum(opp_deq) / len(opp_deq)

    # ── Main loop ─────────────────────────────────────────────────────────────
    features = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        match_dt = row["match_date"]
        if hasattr(match_dt, "to_pydatetime"):
            match_dt = match_dt.to_pydatetime()

        result = row["result"]

        # ── Elo probs (before update) ─────────────────────────────────────
        home_elo      = elo.get(home)
        away_elo      = elo.get(away)
        home_elo_prob = elo.win_prob(home, away)
        away_elo_prob = elo.win_prob(away, home)

        home_home_elo      = elo_home.get(home)
        away_away_elo      = elo_away.get(away)
        home_home_elo_prob = elo_home.win_prob(home, away)
        away_away_elo_prob = elo_away.win_prob(away, home)

        # ── Overall form ─────────────────────────────────────────────────
        hw, hd, hgf, hga = deque_form(all_results[home])
        aw, ad, agf, aga = deque_form(all_results[away])

        # ── Venue-specific form ───────────────────────────────────────────
        home_vwr, _, home_vgf, home_vga = deque_form(home_results[home])
        away_vwr, _, away_vgf, away_vga = deque_form(away_results[away])

        # ── Fixture congestion ────────────────────────────────────────────
        home_days_since = days_since_last(home_dates[home], match_dt)
        away_days_since = days_since_last(away_dates[away], match_dt)
        home_g14d       = games_in_14d(all_dates[home], match_dt)
        away_g14d       = games_in_14d(all_dates[away], match_dt)

        # ── Opponent quality ──────────────────────────────────────────────
        home_opp_elo = avg_opp_elo(opp_elos[home])
        away_opp_elo = avg_opp_elo(opp_elos[away])

        # ── Shots / xG proxy ─────────────────────────────────────────────
        home_sot_r = sot_ratio(all_results[home])
        away_sot_r = sot_ratio(all_results[away])

        # ── Total shots, corners, cards (from FDUK HS/AS/HC/AC/HY/AY/HR/AR) ─
        h_avg_shots = avg_stat(shots_for[home])
        a_avg_shots = avg_stat(shots_for[away])
        _shots_denom = h_avg_shots + a_avg_shots
        shot_ratio_val = h_avg_shots / _shots_denom if _shots_denom > 0 else 0.5

        h_avg_corners = avg_stat(corners_for[home])
        a_avg_corners = avg_stat(corners_for[away])
        h_avg_yellow  = avg_stat(yellows_for[home])
        a_avg_yellow  = avg_stat(yellows_for[away])
        h_avg_red     = avg_stat(reds_for[home])
        a_avg_red     = avg_stat(reds_for[away])

        # ── Streaks ───────────────────────────────────────────────────────
        home_streak = deque_streak(all_results[home])
        away_streak = deque_streak(all_results[away])

        # ── H2H ──────────────────────────────────────────────────────────
        h2h_key = tuple(sorted([home, away]))

        # H2H stat signals (require h2h_key, computed after it's defined)
        h2h_avg_shots  = avg_h2h_stat(h2h_shots_store[h2h_key])
        h2h_avg_corn_d = avg_h2h_stat(h2h_corners_store[h2h_key])
        h2h_avg_cards  = avg_h2h_stat(h2h_cards_store[h2h_key])

        h2h_deq = h2h_store[h2h_key]
        if h2h_deq:
            # True entries = canonical first team won; map to home's win rate
            canonical_first = h2h_key[0]
            h2h_home_wins = sum(
                1 for won_by_first in h2h_deq
                if (home == canonical_first) == won_by_first
            ) / len(h2h_deq)
        else:
            h2h_home_wins = 0.5
        h2h_n = len(h2h_deq)

        # ── League + month cyclic ─────────────────────────────────────────
        league_enc = get_league_enc(row.get("league", "unknown"))
        month = match_dt.month if hasattr(match_dt, "month") else 1
        month_sin = math.sin(2 * math.pi * month / 12)
        month_cos = math.cos(2 * math.pi * month / 12)

        feat = {
            # Overall Elo
            "home_elo":            home_elo,
            "away_elo":            away_elo,
            "elo_diff":            home_elo - away_elo,
            "home_elo_prob":       home_elo_prob,
            "away_elo_prob":       away_elo_prob,
            # Venue Elo
            "home_home_elo_prob":  home_home_elo_prob,
            "away_away_elo_prob":  away_away_elo_prob,
            "home_home_elo":       home_home_elo,
            "away_away_elo":       away_away_elo,
            # Overall form
            "home_win_rate":       hw,
            "home_draw_rate":      hd,
            "home_goals_for":      hgf,
            "home_goals_against":  hga,
            "away_win_rate":       aw,
            "away_draw_rate":      ad,
            "away_goals_for":      agf,
            "away_goals_against":  aga,
            "home_goal_diff":      hgf - hga,
            "away_goal_diff":      agf - aga,
            "home_form_pts":       hw * 3 + hd,
            "away_form_pts":       aw * 3 + ad,
            # Venue-specific form
            "home_home_win_rate":  home_vwr,
            "away_away_win_rate":  away_vwr,
            "home_home_goals_for": home_vgf,
            "away_away_goals_for": away_vgf,
            # Fixture congestion
            "home_days_since_last": home_days_since,
            "away_days_since_last": away_days_since,
            "home_games_14d":       home_g14d,
            "away_games_14d":       away_g14d,
            # Opponent quality
            "home_avg_opp_elo":    home_opp_elo,
            "away_avg_opp_elo":    away_opp_elo,
            # xG proxy
            "home_sot_ratio":      home_sot_r,
            "away_sot_ratio":      away_sot_r,
            # Total shots (FDUK HS/AS)
            "home_avg_shots":      h_avg_shots,
            "away_avg_shots":      a_avg_shots,
            "shot_ratio":          shot_ratio_val,
            # Corners (FDUK HC/AC)
            "home_avg_corners":    h_avg_corners,
            "away_avg_corners":    a_avg_corners,
            "corner_diff":         h_avg_corners - a_avg_corners,
            # Cards (FDUK HY/AY/HR/AR)
            "home_avg_yellow":     h_avg_yellow,
            "away_avg_yellow":     a_avg_yellow,
            "home_avg_red":        h_avg_red,
            "away_avg_red":        a_avg_red,
            # H2H stat signals
            "h2h_avg_total_shots": h2h_avg_shots,
            "h2h_avg_corner_diff": h2h_avg_corn_d,
            "h2h_avg_cards":       h2h_avg_cards,
            # Streaks
            "home_win_streak":     home_streak,
            "away_win_streak":     away_streak,
            # H2H
            "h2h_home_win_rate":   h2h_home_wins,
            "h2h_games":           h2h_n,
            # Context
            "league_enc":          league_enc,
            "month_sin":           month_sin,
            "month_cos":           month_cos,
        }

        # ── Update Elo after feature extraction ───────────────────────────
        margin = 1.0
        if result == "home":
            margin = 1 + (row["home_score"] - row["away_score"]) * 0.1
            elo.update(home, away, margin)
            elo_home.update(home, away, margin)
        elif result == "away":
            margin = 1 + (row["away_score"] - row["home_score"]) * 0.1
            elo.update(away, home, margin)
            elo_away.update(away, home, margin)

        # ── Update deques after feature extraction ────────────────────────
        hst = row.get("home_shots_on_target")
        ast = row.get("away_shots_on_target")
        if hasattr(hst, "item"):  # handle numpy int
            hst = hst.item()
        if hasattr(ast, "item"):
            ast = ast.item()
        sot_total = (int(hst) + int(ast)) if (hst is not None and ast is not None
                                               and not (isinstance(hst, float) and math.isnan(hst))
                                               and not (isinstance(ast, float) and math.isnan(ast))) else None

        home_entry = (result == "home", result == "draw",
                      row["home_score"], row["away_score"],
                      int(hst) if hst is not None and not (isinstance(hst, float) and math.isnan(hst)) else None,
                      sot_total)
        away_entry = (result == "away", result == "draw",
                      row["away_score"], row["home_score"],
                      int(ast) if ast is not None and not (isinstance(ast, float) and math.isnan(ast)) else None,
                      sot_total)

        all_results[home].append(home_entry)
        all_results[away].append(away_entry)
        home_results[home].append(home_entry)
        away_results[away].append(away_entry)

        all_dates[home].append(match_dt)
        all_dates[away].append(match_dt)
        home_dates[home].append(match_dt)
        away_dates[away].append(match_dt)

        opp_elos[home].append(elo.get(away))
        opp_elos[away].append(elo.get(home))

        h2h_results_val = (result == "home") if home == h2h_key[0] else (result == "away")
        h2h_store[h2h_key].append(h2h_results_val)

        # ── Update additional stat deques ─────────────────────────────────
        def _safe_int(col):
            v = row.get(col)
            if v is None: return None
            if hasattr(v, "item"): v = v.item()
            if isinstance(v, float) and math.isnan(v): return None
            try: return int(v)
            except (TypeError, ValueError): return None

        hs_val = _safe_int("home_shots");  as_val = _safe_int("away_shots")
        hc_val = _safe_int("home_corners"); ac_val = _safe_int("away_corners")
        hy_val = _safe_int("home_yellows"); ay_val = _safe_int("away_yellows")
        hr_val = _safe_int("home_reds");    ar_val = _safe_int("away_reds")

        if hs_val is not None:
            shots_for[home].append(hs_val)
            shots_for[away].append(as_val if as_val is not None else 0)
        if hc_val is not None:
            corners_for[home].append(hc_val)
            corners_for[away].append(ac_val if ac_val is not None else 0)
        if hy_val is not None:
            yellows_for[home].append(hy_val)
            yellows_for[away].append(ay_val if ay_val is not None else 0)
        if hr_val is not None:
            reds_for[home].append(hr_val)
            reds_for[away].append(ar_val if ar_val is not None else 0)

        # H2H stat signals — only update when data present
        if hs_val is not None and as_val is not None:
            h2h_shots_store[h2h_key].append(hs_val + as_val)
        if hc_val is not None and ac_val is not None:
            _corn_d = hc_val - ac_val if home == h2h_key[0] else ac_val - hc_val
            h2h_corners_store[h2h_key].append(_corn_d)
        total_cards = sum(v for v in [hy_val, ay_val, hr_val, ar_val] if v is not None)
        if any(v is not None for v in [hy_val, ay_val, hr_val, ar_val]):
            h2h_cards_store[h2h_key].append(total_cards)

        # Target: 0=away, 1=draw, 2=home
        feat["target"]   = 2 if result == "home" else (1 if result == "draw" else 0)
        feat["match_id"] = row.get("match_id", "")
        feat["match_date"] = row["match_date"]
        features.append(feat)

    return pd.DataFrame(features)


# ── Tennis Feature Engineering ─────────────────────────────────────────────────

def build_tennis_features(df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    """
    Build tennis match features — O(n) using deques.

    Expects: player1 (winner), player2 (loser), match_date, league (surface),
             match_id, target (1 if player1 wins, default 1 for ATP data)
    Optional: p1_rank, p2_rank, p1_sets_won, p2_sets_won

    Features: overall + surface Elo, rolling form, surface-specific form,
              H2H record, ranking, win streak, sets dominance.
    """
    df = df.sort_values("match_date").reset_index(drop=True).copy()

    # ── Elo engines (overall + per surface) ──────────────────────────────────
    elo_overall = EloRating(k=32)
    elo_surf    = {s: EloRating(k=32) for s in ["Hard", "Clay", "Grass", "Carpet"]}

    # ── Per-player deques ─────────────────────────────────────────────────────
    # Entry: (won: bool, sets_won: int, sets_lost: int)
    all_results  = defaultdict(lambda: deque(maxlen=lookback))
    surf_results = defaultdict(lambda: defaultdict(lambda: deque(maxlen=lookback)))
    # H2H: key = canonical sorted tuple, value = deque of (p1_canonical_won: bool)
    h2h_store    = defaultdict(lambda: deque(maxlen=20))
    # Fatigue: last match date per player (updated after feature extraction)
    last_match_date: dict = {}

    # ── Tournament tier lookup ────────────────────────────────────────────────
    _TIER_KEYWORDS = {
        4: ["ausopen", "aus open", "australian open", "frenchopen", "french open",
            "roland garros", "wimbledon", "usopen", "us open"],
        3: ["masters 1000", "masters1000", "indian wells", "miami open",
            "monte carlo", "madrid open", "rome", "internazionali",
            "canada", "montreal", "toronto", "cincinnati", "shanghai",
            "paris masters", "rolex paris"],
        2: ["500", "barcelona", "halle", "queen's club", "queens club",
            "washington", "tokyo", "vienna", "basel", "dubai",
            "acapulco", "rio", "rotterdam", "marseille", "lyon"],
    }

    def _tournament_tier(league_str: str) -> int:
        if not league_str:
            return 1
        low = league_str.lower()
        for tier, keywords in _TIER_KEYWORDS.items():
            if any(kw in low for kw in keywords):
                return tier
        return 1

    features = []

    for _, row in df.iterrows():
        p1   = row["player1"]   # winner in historical data
        p2   = row["player2"]   # loser
        surf = row.get("league", "Hard")
        se   = elo_surf.get(surf, elo_surf["Hard"])

        # ── Elo probs (before update) ─────────────────────────────────────
        p1_elo         = elo_overall.get(p1)
        p2_elo         = elo_overall.get(p2)
        p1_elo_prob    = elo_overall.win_prob(p1, p2)
        p1_surf_prob   = se.win_prob(p1, p2)

        # ── Overall rolling form ─────────────────────────────────────────
        def form_stats(deq):
            if not deq: return 0.5, 0.0, 0.0
            wr = sum(e[0] for e in deq) / len(deq)
            sw = sum(e[1] for e in deq) / len(deq)
            sl = sum(e[2] for e in deq) / len(deq)
            return wr, sw, sl

        p1_wr, p1_sw, p1_sl = form_stats(all_results[p1])
        p2_wr, p2_sw, p2_sl = form_stats(all_results[p2])
        p1_surf_wr, _, _    = form_stats(surf_results[p1][surf])
        p2_surf_wr, _, _    = form_stats(surf_results[p2][surf])

        # ── Win streak ────────────────────────────────────────────────────
        def streak(deq):
            s = 0
            for e in reversed(deq):
                if e[0]: s += 1
                else: break
            return s

        p1_streak = streak(all_results[p1])
        p2_streak = streak(all_results[p2])

        # ── H2H ──────────────────────────────────────────────────────────
        h2h_key  = tuple(sorted([p1, p2]))
        h2h_deq  = h2h_store[h2h_key]
        if h2h_deq:
            canonical_first = h2h_key[0]
            p1_h2h_wr = sum(1 for won_first in h2h_deq
                            if (p1 == canonical_first) == won_first) / len(h2h_deq)
        else:
            p1_h2h_wr = 0.5
        h2h_n = len(h2h_deq)

        # ── Ranking (optional) ────────────────────────────────────────────
        p1_rank = row.get("p1_rank") or 200.0
        p2_rank = row.get("p2_rank") or 200.0
        try:
            p1_rank = float(p1_rank) if p1_rank else 200.0
            p2_rank = float(p2_rank) if p2_rank else 200.0
        except (ValueError, TypeError):
            p1_rank = p2_rank = 200.0
        # Normalise to [0,1]: lower rank = better (rank 1 → 1.0, rank 200+ → ~0)
        p1_rank_norm = 1.0 / (1.0 + math.log1p(max(p1_rank - 1, 0)))
        p2_rank_norm = 1.0 / (1.0 + math.log1p(max(p2_rank - 1, 0)))

        # ── Surface encoding ──────────────────────────────────────────────
        surf_enc = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}.get(surf, 0)

        # ── Fatigue: days since last match ────────────────────────────────
        match_ts = pd.Timestamp(row["match_date"])
        _DEFAULT_REST = 30  # assume rested if no prior match in data
        p1_last = last_match_date.get(p1)
        p2_last = last_match_date.get(p2)
        p1_days_rest = int((match_ts - p1_last).days) if p1_last is not None else _DEFAULT_REST
        p2_days_rest = int((match_ts - p2_last).days) if p2_last is not None else _DEFAULT_REST
        # Cap at 30 to avoid extreme values from long breaks
        p1_days_rest = min(p1_days_rest, _DEFAULT_REST)
        p2_days_rest = min(p2_days_rest, _DEFAULT_REST)

        # ── Tournament tier ───────────────────────────────────────────────
        tier = _tournament_tier(surf)

        feat = {
            # Overall Elo
            "p1_elo":               p1_elo,
            "p2_elo":               p2_elo,
            "elo_diff":             p1_elo - p2_elo,
            "p1_overall_elo_prob":  p1_elo_prob,
            # Surface Elo
            "p1_surf_elo":          se.get(p1),
            "p2_surf_elo":          se.get(p2),
            "surf_elo_diff":        se.get(p1) - se.get(p2),
            "p1_surface_elo_prob":  p1_surf_prob,
            # Overall form
            "p1_winrate":           p1_wr,
            "p2_winrate":           p2_wr,
            "winrate_diff":         p1_wr - p2_wr,
            "p1_sets_won_avg":      p1_sw,
            "p1_sets_lost_avg":     p1_sl,
            "p2_sets_won_avg":      p2_sw,
            # Surface form
            "p1_surface_winrate":   p1_surf_wr,
            "p2_surface_winrate":   p2_surf_wr,
            "surf_winrate_diff":    p1_surf_wr - p2_surf_wr,
            # H2H
            "p1_h2h_winrate":       p1_h2h_wr,
            "h2h_games":            h2h_n,
            # Streaks
            "p1_streak":            p1_streak,
            "p2_streak":            p2_streak,
            # Ranking
            "p1_rank_norm":         p1_rank_norm,
            "p2_rank_norm":         p2_rank_norm,
            "rank_norm_diff":       p1_rank_norm - p2_rank_norm,
            # Context
            "surface_enc":          surf_enc,
            # Fatigue
            "p1_days_rest":         p1_days_rest,
            "p2_days_rest":         p2_days_rest,
            "rest_diff":            p1_days_rest - p2_days_rest,
            # Tournament tier (1=ATP250, 2=ATP500, 3=Masters1000, 4=GrandSlam)
            "tournament_tier":      tier,
        }

        # ── Update Elo (after feature extraction) ────────────────────────
        elo_overall.update(p1, p2)
        se.update(p1, p2)

        # ── Update deques (after feature extraction) ─────────────────────
        p1_sets = row.get("p1_sets_won", 0) or 0
        p2_sets = row.get("p2_sets_won", 0) or 0
        try: p1_sets = int(p1_sets)
        except: p1_sets = 0
        try: p2_sets = int(p2_sets)
        except: p2_sets = 0

        all_results[p1].append((True,  p1_sets, p2_sets))
        all_results[p2].append((False, p2_sets, p1_sets))
        surf_results[p1][surf].append((True,  p1_sets, p2_sets))
        surf_results[p2][surf].append((False, p2_sets, p1_sets))

        h2h_won_first = (p1 == h2h_key[0])
        h2h_store[h2h_key].append(h2h_won_first)

        # Update last-match date AFTER feature extraction (no leakage)
        last_match_date[p1] = match_ts
        last_match_date[p2] = match_ts

        feat["target"]     = int(row.get("target", 1))
        feat["match_id"]   = row.get("match_id", "")
        feat["match_date"] = row["match_date"]
        features.append(feat)

    return pd.DataFrame(features)


def load_soccer_df() -> pd.DataFrame:
    """Load soccer match data from DB."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT match_id, home_team, away_team, league, match_date,
               home_score, away_score, status,
               home_shots_on_target, away_shots_on_target,
               home_shots, away_shots, home_corners, away_corners,
               home_yellows, away_yellows, home_reds, away_reds
        FROM matches
        WHERE sport = 'soccer' AND status = 'finished'
          AND home_score IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    return pd.DataFrame(rows, columns=cols)


def load_cs2_df() -> pd.DataFrame:
    """Load CS2 match data from DB. player1 = winner in historical data."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT match_id, player1, player2, league, match_date, winner, status
        FROM matches
        WHERE sport = 'cs2' AND status = 'finished'
          AND winner IS NOT NULL AND player1 IS NOT NULL AND player2 IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    df = pd.DataFrame(rows, columns=cols)
    # Normalise: reorder so player1 is always the winner (mirrors tennis training assumption)
    if not df.empty:
        swap = df["winner"] == df["player2"]
        df.loc[swap, ["player1", "player2"]] = df.loc[swap, ["player2", "player1"]].values
    df["target"] = 1   # player1 always wins in the normalised view
    return df


def build_cs2_features(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Build CS2 match features using Elo + rolling form + H2H.
    Same chronological-deque structure as tennis; no surface dimension.
    Input df must have: player1 (winner), player2 (loser), match_date, match_id.
    """
    df = df.sort_values("match_date").reset_index(drop=True).copy()

    elo          = EloRating(k=32)
    all_results  = defaultdict(lambda: deque(maxlen=lookback))
    h2h_store    = defaultdict(lambda: deque(maxlen=20))

    features = []

    for _, row in df.iterrows():
        t1 = row["player1"]   # winner in historical rows
        t2 = row["player2"]   # loser

        # ── Elo (before update) ──────────────────────────────────────────────
        t1_elo = elo.get(t1)
        t2_elo = elo.get(t2)
        elo_diff = t1_elo - t2_elo
        elo_win_prob = elo.win_prob(t1, t2)

        # ── Rolling form ─────────────────────────────────────────────────────
        def _winrate(deq):
            if not deq: return 0.5
            return sum(deq) / len(deq)

        def _streak(deq):
            s = 0
            for r in reversed(deq):
                if r: s += 1
                else: break
            return s

        t1_wr     = _winrate(all_results[t1])
        t2_wr     = _winrate(all_results[t2])
        t1_streak = _streak(all_results[t1])
        t2_streak = _streak(all_results[t2])
        t1_recent = _winrate(deque(list(all_results[t1])[-5:]))
        t2_recent = _winrate(deque(list(all_results[t2])[-5:]))

        # ── H2H ─────────────────────────────────────────────────────────────
        h2h_key = tuple(sorted([t1, t2]))
        h2h_deq = h2h_store[h2h_key]
        if h2h_deq:
            canonical_first = h2h_key[0]
            t1_h2h_wr = sum(1 for won_first in h2h_deq
                            if (t1 == canonical_first) == won_first) / len(h2h_deq)
        else:
            t1_h2h_wr = 0.5
        h2h_n = len(h2h_deq)

        feat = {
            "t1_elo":          t1_elo,
            "t2_elo":          t2_elo,
            "elo_diff":        elo_diff,
            "elo_win_prob":    elo_win_prob,
            "t1_winrate":      t1_wr,
            "t2_winrate":      t2_wr,
            "winrate_diff":    t1_wr - t2_wr,
            "t1_recent_form":  t1_recent,
            "t2_recent_form":  t2_recent,
            "recent_form_diff": t1_recent - t2_recent,
            "t1_h2h_winrate":  t1_h2h_wr,
            "h2h_games":       h2h_n,
            "t1_streak":       t1_streak,
            "t2_streak":       t2_streak,
            "streak_diff":     t1_streak - t2_streak,
            "target":          int(row.get("target", 1)),
            "match_id":        row.get("match_id", ""),
            "match_date":      row["match_date"],
        }
        features.append(feat)

        # ── Update state (after feature extraction) ──────────────────────────
        elo.update(t1, t2)
        all_results[t1].append(True)
        all_results[t2].append(False)
        h2h_store[h2h_key].append(t1 == h2h_key[0])

    return pd.DataFrame(features)


def build_btts_features(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """
    Build BTTS (Both Teams To Score) features — binary target per match.
    target = 1 if home_score > 0 AND away_score > 0, else 0.

    Features: team-level scoring/conceding rates, clean sheet rates, H2H BTTS
    rate, ELO difference, form, league, month seasonality.

    Requires columns: home_team, away_team, home_score, away_score, match_date,
                      league, match_id.
    """
    df = df.sort_values("match_date").reset_index(drop=True).copy()

    elo = EloRating(k=20)

    # Per-team deques: (scored: bool, conceded_gt0: bool, goals_for, goals_against)
    all_results  = defaultdict(lambda: deque(maxlen=lookback))
    home_results = defaultdict(lambda: deque(maxlen=lookback))
    away_results = defaultdict(lambda: deque(maxlen=lookback))
    h2h_btts     = defaultdict(lambda: deque(maxlen=10))    # True if BTTS in H2H match

    league_encoder: dict[str, int] = {}

    def _enc(league: str) -> int:
        if league not in league_encoder:
            league_encoder[league] = len(league_encoder)
        return league_encoder[league]

    def _rates(deq):
        """Returns (btts_rate, scoring_rate, concede_rate, clean_sheet_rate)."""
        if not deq:
            return 0.5, 1.2, 1.2, 0.2
        btts_r   = sum(1 for e in deq if e[0] and e[1]) / len(deq)
        score_r  = sum(e[2] for e in deq) / len(deq)
        conc_r   = sum(e[3] for e in deq) / len(deq)
        cs_r     = sum(1 for e in deq if e[3] == 0) / len(deq)
        return btts_r, score_r, conc_r, cs_r

    features = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        match_dt = row["match_date"]
        if hasattr(match_dt, "to_pydatetime"):
            match_dt = match_dt.to_pydatetime()

        hs = row.get("home_score", 0) or 0
        as_ = row.get("away_score", 0) or 0

        # ── ELO (before update) ──────────────────────────────────────────
        elo_diff = elo.get(home) - elo.get(away)

        # ── Team stats (before update) ───────────────────────────────────
        h_btts_all, h_score_all, h_conc_all, h_cs_all = _rates(all_results[home])
        a_btts_all, a_score_all, a_conc_all, a_cs_all = _rates(all_results[away])
        h_btts_home, h_score_home, h_conc_home, _ = _rates(home_results[home])
        a_btts_away, a_score_away, a_conc_away, _ = _rates(away_results[away])

        # ── H2H BTTS ─────────────────────────────────────────────────────
        h2h_key = tuple(sorted([home, away]))
        h2h_btts_r = sum(h2h_btts[h2h_key]) / len(h2h_btts[h2h_key]) if h2h_btts[h2h_key] else 0.5

        # ── Context ───────────────────────────────────────────────────────
        league_enc = _enc(row.get("league", "unknown"))
        month = match_dt.month if hasattr(match_dt, "month") else 1
        month_sin = math.sin(2 * math.pi * month / 12)
        month_cos = math.cos(2 * math.pi * month / 12)

        feat = {
            "elo_diff":             elo_diff,
            "home_btts_rate":       h_btts_all,
            "away_btts_rate":       a_btts_all,
            "home_scoring_rate":    h_score_all,
            "away_scoring_rate":    a_score_all,
            "home_concede_rate":    h_conc_all,
            "away_concede_rate":    a_conc_all,
            "home_clean_sheet":     h_cs_all,
            "away_clean_sheet":     a_cs_all,
            "home_btts_home":       h_btts_home,
            "home_scoring_home":    h_score_home,
            "home_concede_home":    h_conc_home,
            "away_btts_away":       a_btts_away,
            "away_scoring_away":    a_score_away,
            "away_concede_away":    a_conc_away,
            "h2h_btts_rate":        h2h_btts_r,
            "league_enc":           league_enc,
            "month_sin":            month_sin,
            "month_cos":            month_cos,
        }

        # ── Update ELO ───────────────────────────────────────────────────
        result = ("home" if hs > as_ else ("away" if as_ > hs else "draw"))
        if result == "home":
            elo.update(home, away)
        elif result == "away":
            elo.update(away, home)

        # ── Update deques ─────────────────────────────────────────────────
        home_entry = (hs > 0, as_ > 0, hs, as_)
        away_entry = (as_ > 0, hs > 0, as_, hs)
        all_results[home].append(home_entry)
        all_results[away].append(away_entry)
        home_results[home].append(home_entry)
        away_results[away].append(away_entry)
        h2h_btts[h2h_key].append(hs > 0 and as_ > 0)

        feat["target"]     = int(hs > 0 and as_ > 0)
        feat["match_id"]   = row.get("match_id", "")
        feat["match_date"] = row["match_date"]
        features.append(feat)

    return pd.DataFrame(features)


def load_tennis_df() -> pd.DataFrame:
    """Load tennis match data from DB (ATP + WTA combined)."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT match_id, player1, player2, league, match_date, winner, status,
               p1_rank, p2_rank, p1_sets_won, p2_sets_won
        FROM matches
        WHERE sport = 'tennis' AND status = 'finished'
          AND winner IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    return pd.DataFrame(rows, columns=cols)


# ── Cricket Feature Engineering ────────────────────────────────────────────────

def load_cricket_df() -> pd.DataFrame:
    """Load cricket match data from DB. home_team = winner-side in normalised rows."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT match_id, home_team, away_team, league, match_date,
               winner, toss_winner, toss_decision, venue, status
        FROM matches
        WHERE sport = 'cricket' AND status = 'finished'
          AND winner IS NOT NULL AND home_team IS NOT NULL AND away_team IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    df = pd.DataFrame(rows, columns=cols)
    # Normalise: home_team = team1 (not necessarily winner),
    # add binary target: 1 if home_team wins
    if not df.empty:
        df["target"] = (df["winner"] == df["home_team"]).astype(int)
    return df


def build_cricket_features(df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    """
    Build T20/ODI cricket match features using Elo + rolling form + toss stats.

    Expects columns: home_team, away_team, match_date, league, winner,
                     toss_winner, toss_decision, venue, target, match_id.

    Features:
      - Overall Elo (home vs away)
      - Rolling form (win rate last lookback matches, home/away split)
      - H2H record at venue
      - Toss winner advantage: historical win rate when team wins toss at venue
      - Batting-first vs chasing win rate at venue
      - Home-ground indicator + home team form
      - Match format encoding (T20, ODI, Test)
      - Seasonality (month)
    """
    df = df.sort_values("match_date").reset_index(drop=True).copy()

    elo          = EloRating(k=24)          # lower K than tennis — team sport, less volatility
    all_results  = defaultdict(lambda: deque(maxlen=lookback))
    home_results = defaultdict(lambda: deque(maxlen=lookback))   # when playing as home
    away_results = defaultdict(lambda: deque(maxlen=lookback))   # when playing as away
    h2h_store    = defaultdict(lambda: deque(maxlen=20))

    # Venue-level stats: toss → win rate
    venue_toss_bat   = defaultdict(lambda: [0, 0])   # [wins_batting_first, total_bat]
    venue_toss_field = defaultdict(lambda: [0, 0])   # [wins_fielding_first, total_field]
    venue_home_wins  = defaultdict(lambda: [0, 0])   # [home_wins, total] per venue

    FORMAT_ENC = {"T20": 0, "T20I": 0, "IT20": 0, "ODI": 1, "ODXI": 1, "Test": 2,
                  "TestD/N": 2, "MDM": 2}

    features = []

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        if home is None or away is None:
            continue  # malformed history row (missing team names) — skip
        match_dt = pd.Timestamp(row["match_date"])
        venue = str(row.get("venue") or "Unknown")
        fmt   = str(row.get("league") or "T20")
        toss_w = str(row.get("toss_winner") or "")
        toss_d = str(row.get("toss_decision") or "")

        # ── Elo (before update) ──────────────────────────────────────────────
        home_elo      = elo.get(home)
        away_elo      = elo.get(away)
        home_elo_prob = elo.win_prob(home, away)

        # ── Rolling form ─────────────────────────────────────────────────────
        def _wr(deq):
            return sum(deq) / len(deq) if deq else 0.5

        home_overall_wr = _wr(all_results[home])
        away_overall_wr = _wr(all_results[away])
        home_home_wr    = _wr(home_results[home])   # home team's form at home ground
        away_away_wr    = _wr(away_results[away])   # away team's form away

        def _streak(deq):
            s = 0
            for r in reversed(deq):
                if r: s += 1
                else: break
            return s

        home_streak = _streak(all_results[home])
        away_streak = _streak(all_results[away])

        # ── H2H ──────────────────────────────────────────────────────────────
        h2h_key = tuple(sorted([home, away]))
        h2h_deq = h2h_store[h2h_key]
        if h2h_deq:
            canonical_first = h2h_key[0]
            home_h2h_wr = sum(1 for won_first in h2h_deq
                              if (home == canonical_first) == won_first) / len(h2h_deq)
        else:
            home_h2h_wr = 0.5
        h2h_n = len(h2h_deq)

        # ── Toss advantage at this venue ─────────────────────────────────────
        vk = venue[:30]  # truncate key for storage
        bat_wins, bat_total   = venue_toss_bat[vk]
        field_wins, fld_total = venue_toss_field[vk]
        bat_win_rate   = bat_wins   / bat_total   if bat_total   > 0 else 0.5
        field_win_rate = field_wins / fld_total   if fld_total   > 0 else 0.5

        # Did home team win the toss?
        home_toss_win = 1 if toss_w == home else (0 if toss_w == away else 0)
        # Is home team batting first?
        if home_toss_win:
            home_batting_first = 1 if toss_d == "bat" else 0
        else:
            home_batting_first = 0 if toss_d == "bat" else 1   # away bats → home fields

        # Toss-win advantage at venue: expected win rate given home team won toss
        if home_toss_win:
            toss_venue_advantage = bat_win_rate if home_batting_first else field_win_rate
        else:
            toss_venue_advantage = (1 - bat_win_rate) if home_batting_first else (1 - field_win_rate)

        # ── Venue home-ground win rate ────────────────────────────────────────
        hw, ht = venue_home_wins[vk]
        venue_home_win_rate = hw / ht if ht > 0 else 0.5

        # ── Format encoding ───────────────────────────────────────────────────
        fmt_enc = FORMAT_ENC.get(fmt, 0)

        # ── Seasonality ───────────────────────────────────────────────────────
        month = match_dt.month
        month_sin = math.sin(2 * math.pi * month / 12)
        month_cos = math.cos(2 * math.pi * month / 12)

        feat = {
            "home_elo":            home_elo,
            "away_elo":            away_elo,
            "elo_diff":            home_elo - away_elo,
            "home_elo_prob":       home_elo_prob,
            "home_overall_wr":     home_overall_wr,
            "away_overall_wr":     away_overall_wr,
            "wr_diff":             home_overall_wr - away_overall_wr,
            "home_home_wr":        home_home_wr,
            "away_away_wr":        away_away_wr,
            "home_streak":         home_streak,
            "away_streak":         away_streak,
            "streak_diff":         home_streak - away_streak,
            "home_h2h_wr":         home_h2h_wr,
            "h2h_n":               h2h_n,
            "home_toss_win":       home_toss_win,
            "home_batting_first":  home_batting_first,
            "toss_venue_adv":      toss_venue_advantage,
            "bat_win_rate_venue":  bat_win_rate,
            "field_win_rate_venue":field_win_rate,
            "venue_home_win_rate": venue_home_win_rate,
            "format_enc":          fmt_enc,
            "month_sin":           month_sin,
            "month_cos":           month_cos,
            "target":              int(row.get("target", 1)),
            "match_id":            row.get("match_id", ""),
            "match_date":          row["match_date"],
        }
        features.append(feat)

        # ── Update state after feature extraction ─────────────────────────────
        home_won = row["target"] == 1
        elo.update(home if home_won else away, away if home_won else home)
        all_results[home].append(home_won)
        all_results[away].append(not home_won)
        home_results[home].append(home_won)
        away_results[away].append(not home_won)
        h2h_store[h2h_key].append(home == h2h_key[0] if home_won else away == h2h_key[0])

        # Update venue toss stats
        toss_winner_batted = toss_d == "bat"
        toss_winner_won    = (toss_w == home and home_won) or (toss_w == away and not home_won)
        if toss_winner_batted:
            venue_toss_bat[vk][1] += 1
            if toss_winner_won: venue_toss_bat[vk][0] += 1
        else:
            venue_toss_field[vk][1] += 1
            if toss_winner_won: venue_toss_field[vk][0] += 1
        venue_home_wins[vk][1] += 1
        if home_won: venue_home_wins[vk][0] += 1

    return pd.DataFrame(features)


# ── CS2 Map Feature Engineering ────────────────────────────────────────────────

def load_cs2_map_df() -> pd.DataFrame:
    """
    Load CS2 map-level results. team1 = winner in normalised rows.
    Returns one row per map with map_name as a key feature.
    """
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT m.match_id, m.map_number, m.map_name,
               m.team1, m.team2, m.team1_score, m.team2_score,
               m.winner, m.match_date
        FROM cs2_maps m
        WHERE m.winner IS NOT NULL AND m.team1 IS NOT NULL AND m.team2 IS NOT NULL
        ORDER BY m.match_date, m.match_id, m.map_number
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        # Normalise so team1 is always the winner
        swap = df["winner"] == df["team2"]
        df.loc[swap, ["team1", "team2"]] = df.loc[swap, ["team2", "team1"]].values
        df.loc[swap, ["team1_score", "team2_score"]] = \
            df.loc[swap, ["team2_score", "team1_score"]].values
    df["target"] = 1   # team1 always wins after normalisation
    # Create a unique map-row id for feature building
    df["map_match_id"] = df["match_id"] + "_map" + df["map_number"].astype(str)
    return df


def build_cs2_map_features(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Build CS2 map-level features:
      - Map-specific Elo per team (separate Elo per map name)
      - Overall Elo across all maps
      - Rolling map win rate on this specific map (lookback=20)
      - Overall win rate on all maps
      - H2H record on this specific map
      - Round difference (team1_score - team2_score average)
      - Map pool depth (how many maps played on this map)

    Input df: team1 (winner), team2 (loser), map_name, match_date, match_id, target.
    """
    df = df.sort_values(["match_date", "match_id", "map_number"]).reset_index(drop=True).copy()

    elo_overall = EloRating(k=32)
    elo_per_map = defaultdict(lambda: EloRating(k=32))

    all_results     = defaultdict(lambda: deque(maxlen=lookback))
    map_results     = defaultdict(lambda: defaultdict(lambda: deque(maxlen=lookback)))
    h2h_overall     = defaultdict(lambda: deque(maxlen=30))
    h2h_per_map     = defaultdict(lambda: defaultdict(lambda: deque(maxlen=20)))
    round_diff_deq  = defaultdict(lambda: defaultdict(lambda: deque(maxlen=lookback)))  # avg rd diff

    features = []

    for _, row in df.iterrows():
        t1  = row["team1"]
        t2  = row["team2"]
        map_name = str(row.get("map_name") or "Unknown")
        elo_map  = elo_per_map[map_name]

        # ── Elo (before update) ──────────────────────────────────────────────
        t1_elo_overall  = elo_overall.get(t1)
        t2_elo_overall  = elo_overall.get(t2)
        t1_elo_map      = elo_map.get(t1)
        t2_elo_map      = elo_map.get(t2)
        overall_prob    = elo_overall.win_prob(t1, t2)
        map_prob        = elo_map.win_prob(t1, t2)

        # ── Form ─────────────────────────────────────────────────────────────
        def _wr(deq):
            return sum(deq) / len(deq) if deq else 0.5

        t1_overall_wr = _wr(all_results[t1])
        t2_overall_wr = _wr(all_results[t2])
        t1_map_wr     = _wr(map_results[t1][map_name])
        t2_map_wr     = _wr(map_results[t2][map_name])
        t1_map_n      = len(map_results[t1][map_name])
        t2_map_n      = len(map_results[t2][map_name])

        # Average round difference on this map (positive = usually winning side)
        t1_avg_rd = sum(round_diff_deq[t1][map_name]) / len(round_diff_deq[t1][map_name]) \
                    if round_diff_deq[t1][map_name] else 0.0
        t2_avg_rd = sum(round_diff_deq[t2][map_name]) / len(round_diff_deq[t2][map_name]) \
                    if round_diff_deq[t2][map_name] else 0.0

        # ── H2H ──────────────────────────────────────────────────────────────
        h2h_key = tuple(sorted([t1, t2]))

        def _h2h_wr(deq):
            if not deq: return 0.5
            canonical = h2h_key[0]
            return sum(1 for w in deq if (t1 == canonical) == w) / len(deq)

        t1_h2h_overall_wr = _h2h_wr(h2h_overall[h2h_key])
        t1_h2h_map_wr     = _h2h_wr(h2h_per_map[h2h_key][map_name])
        h2h_overall_n     = len(h2h_overall[h2h_key])
        h2h_map_n         = len(h2h_per_map[h2h_key][map_name])

        # ── Map name encoding ─────────────────────────────────────────────────
        MAP_POOL = ["Inferno", "Mirage", "Nuke", "Overpass", "Vertigo",
                    "Ancient", "Anubis", "Dust2", "Cache", "Train", "Cobblestone"]
        map_enc = MAP_POOL.index(map_name) if map_name in MAP_POOL else len(MAP_POOL)

        feat = {
            "t1_elo_overall":    t1_elo_overall,
            "t2_elo_overall":    t2_elo_overall,
            "elo_overall_diff":  t1_elo_overall - t2_elo_overall,
            "elo_overall_prob":  overall_prob,
            "t1_elo_map":        t1_elo_map,
            "t2_elo_map":        t2_elo_map,
            "elo_map_diff":      t1_elo_map - t2_elo_map,
            "elo_map_prob":      map_prob,
            "t1_overall_wr":     t1_overall_wr,
            "t2_overall_wr":     t2_overall_wr,
            "overall_wr_diff":   t1_overall_wr - t2_overall_wr,
            "t1_map_wr":         t1_map_wr,
            "t2_map_wr":         t2_map_wr,
            "map_wr_diff":       t1_map_wr - t2_map_wr,
            "t1_map_n":          t1_map_n,
            "t2_map_n":          t2_map_n,
            "t1_avg_round_diff": t1_avg_rd,
            "t2_avg_round_diff": t2_avg_rd,
            "round_diff_diff":   t1_avg_rd - t2_avg_rd,
            "t1_h2h_overall_wr": t1_h2h_overall_wr,
            "t1_h2h_map_wr":     t1_h2h_map_wr,
            "h2h_overall_n":     h2h_overall_n,
            "h2h_map_n":         h2h_map_n,
            "map_enc":           map_enc,
            "target":            int(row.get("target", 1)),
            "match_id":          row.get("map_match_id", row.get("match_id", "")),
            "match_date":        row["match_date"],
        }
        features.append(feat)

        # ── Update state ─────────────────────────────────────────────────────
        elo_overall.update(t1, t2)
        elo_map.update(t1, t2)
        all_results[t1].append(True)
        all_results[t2].append(False)
        map_results[t1][map_name].append(True)
        map_results[t2][map_name].append(False)
        h2h_overall[h2h_key].append(t1 == h2h_key[0])
        h2h_per_map[h2h_key][map_name].append(t1 == h2h_key[0])

        # Round diffs (winner's perspective)
        s1 = row.get("team1_score") or 16
        s2 = row.get("team2_score") or 0
        try:
            s1, s2 = int(s1), int(s2)
        except (TypeError, ValueError):
            s1, s2 = 16, 0
        round_diff_deq[t1][map_name].append(s1 - s2)
        round_diff_deq[t2][map_name].append(s2 - s1)

    return pd.DataFrame(features)


# ── Golf Feature Engineering ───────────────────────────────────────────────────

def load_golf_df() -> pd.DataFrame:
    """
    Load golf H2H matchup data from DB.
    player1 = winner (normalised), player2 = loser.
    league = tournament name.
    """
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT match_id, player1, player2, league, match_date, winner, status
        FROM matches
        WHERE sport = 'golf' AND status = 'finished'
          AND winner IS NOT NULL AND player1 IS NOT NULL AND player2 IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        swap = df["winner"] == df["player2"]
        df.loc[swap, ["player1", "player2"]] = df.loc[swap, ["player2", "player1"]].values
    df["target"] = 1
    return df


def build_golf_features(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    Build golf H2H matchup features using:
      - Overall Elo (skill level, updates match-by-match)
      - Course-specific Elo (separate engine per tournament/course)
      - Rolling finish position form (lower is better in golf)
      - H2H record overall + at this course
      - Recency weighted recent form
      - Tournament tier (major, WGC, regular tour)

    Input: player1 (winner), player2 (loser), match_date, league (tournament), match_id.
    Expects target=1 (player1 always wins in normalised input).
    """
    df = df.sort_values("match_date").reset_index(drop=True).copy()

    elo_overall   = EloRating(k=28)
    elo_per_course = defaultdict(lambda: EloRating(k=28))

    all_results    = defaultdict(lambda: deque(maxlen=lookback))
    course_results = defaultdict(lambda: defaultdict(lambda: deque(maxlen=lookback)))
    h2h_overall    = defaultdict(lambda: deque(maxlen=20))
    h2h_per_course = defaultdict(lambda: defaultdict(lambda: deque(maxlen=10)))

    _MAJOR_KEYWORDS    = ["masters", "us open", "open championship", "the open",
                          "pga championship", "ryder cup", "presidents cup"]
    _WGC_KEYWORDS      = ["wgc", "dell technologies", "fedex", "tour championship",
                          "players championship", "the players"]

    def _tournament_tier(league_str: str) -> int:
        low = (league_str or "").lower()
        if any(k in low for k in _MAJOR_KEYWORDS): return 3
        if any(k in low for k in _WGC_KEYWORDS):   return 2
        return 1

    features = []

    for _, row in df.iterrows():
        p1   = row["player1"]
        p2   = row["player2"]
        course = str(row.get("league") or "Unknown")
        elo_c  = elo_per_course[course]

        # ── Elo (before update) ──────────────────────────────────────────────
        p1_elo_overall  = elo_overall.get(p1)
        p2_elo_overall  = elo_overall.get(p2)
        p1_elo_course   = elo_c.get(p1)
        p2_elo_course   = elo_c.get(p2)
        overall_prob    = elo_overall.win_prob(p1, p2)
        course_prob     = elo_c.win_prob(p1, p2)

        # ── Rolling form ─────────────────────────────────────────────────────
        def _wr(deq):
            return sum(deq) / len(deq) if deq else 0.5

        p1_overall_wr = _wr(all_results[p1])
        p2_overall_wr = _wr(all_results[p2])
        p1_course_wr  = _wr(course_results[p1][course])
        p2_course_wr  = _wr(course_results[p2][course])
        p1_course_n   = len(course_results[p1][course])
        p2_course_n   = len(course_results[p2][course])

        def _streak(deq):
            s = 0
            for r in reversed(deq):
                if r: s += 1
                else: break
            return s

        p1_streak = _streak(all_results[p1])
        p2_streak = _streak(all_results[p2])

        # ── H2H ──────────────────────────────────────────────────────────────
        h2h_key = tuple(sorted([p1, p2]))

        def _h2h_wr(deq):
            if not deq: return 0.5
            canonical = h2h_key[0]
            return sum(1 for w in deq if (p1 == canonical) == w) / len(deq)

        p1_h2h_overall = _h2h_wr(h2h_overall[h2h_key])
        p1_h2h_course  = _h2h_wr(h2h_per_course[h2h_key][course])
        h2h_overall_n  = len(h2h_overall[h2h_key])
        h2h_course_n   = len(h2h_per_course[h2h_key][course])

        tier = _tournament_tier(course)

        match_dt = pd.Timestamp(row["match_date"])
        month = match_dt.month
        month_sin = math.sin(2 * math.pi * month / 12)
        month_cos = math.cos(2 * math.pi * month / 12)

        feat = {
            "p1_elo_overall":   p1_elo_overall,
            "p2_elo_overall":   p2_elo_overall,
            "elo_overall_diff": p1_elo_overall - p2_elo_overall,
            "elo_overall_prob": overall_prob,
            "p1_elo_course":    p1_elo_course,
            "p2_elo_course":    p2_elo_course,
            "elo_course_diff":  p1_elo_course - p2_elo_course,
            "elo_course_prob":  course_prob,
            "p1_overall_wr":    p1_overall_wr,
            "p2_overall_wr":    p2_overall_wr,
            "wr_overall_diff":  p1_overall_wr - p2_overall_wr,
            "p1_course_wr":     p1_course_wr,
            "p2_course_wr":     p2_course_wr,
            "wr_course_diff":   p1_course_wr - p2_course_wr,
            "p1_course_n":      p1_course_n,
            "p2_course_n":      p2_course_n,
            "p1_streak":        p1_streak,
            "p2_streak":        p2_streak,
            "streak_diff":      p1_streak - p2_streak,
            "p1_h2h_overall":   p1_h2h_overall,
            "p1_h2h_course":    p1_h2h_course,
            "h2h_overall_n":    h2h_overall_n,
            "h2h_course_n":     h2h_course_n,
            "tournament_tier":  tier,
            "month_sin":        month_sin,
            "month_cos":        month_cos,
            "target":           int(row.get("target", 1)),
            "match_id":         row.get("match_id", ""),
            "match_date":       row["match_date"],
        }
        features.append(feat)

        # ── Update state ─────────────────────────────────────────────────────
        elo_overall.update(p1, p2)
        elo_c.update(p1, p2)
        all_results[p1].append(True)
        all_results[p2].append(False)
        course_results[p1][course].append(True)
        course_results[p2][course].append(False)
        h2h_overall[h2h_key].append(p1 == h2h_key[0])
        h2h_per_course[h2h_key][course].append(p1 == h2h_key[0])

    return pd.DataFrame(features)


def build_mma_features(match_id: str, conn) -> list:
    """
    Build feature vector for a single MMA match from historical opponent records.
    Returns list of floats for the trained model, or [] if insufficient history.
    Stub: returns empty until enough fight history is collected (min 200 records).
    """
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT player1, player2 FROM matches
            WHERE match_id = %s AND sport = 'mma'
        """, (match_id,))
        row = cur.fetchone()
        if not row:
            return []
        p1, p2 = row

        cur.execute("""
            SELECT COUNT(*) FROM matches
            WHERE sport = 'mma' AND status = 'finished'
              AND (player1 IN (%s, %s) OR player2 IN (%s, %s))
        """, (p1, p2, p1, p2))
        n = cur.fetchone()[0]
        if n < 5:
            return []

        # Placeholder features: win rate delta, total fights delta
        def fighter_wr(name):
            cur.execute("""
                SELECT
                    COUNT(*) FILTER (WHERE winner = %s)::float /
                    NULLIF(COUNT(*), 0)
                FROM matches
                WHERE sport = 'mma' AND status = 'finished'
                  AND (player1 = %s OR player2 = %s)
            """, (name, name, name))
            return cur.fetchone()[0] or 0.5

        p1_wr = fighter_wr(p1)
        p2_wr = fighter_wr(p2)
        return [p1_wr, p2_wr, p1_wr - p2_wr]
    finally:
        cur.close()


def build_darts_features(match_id: str, conn) -> list:
    """
    Build feature vector for a single darts match from historical player records.
    Returns list of floats for the trained model, or [] if insufficient history.
    Stub: returns empty until enough match history is collected (min 200 records).
    """
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT player1, player2 FROM matches
            WHERE match_id = %s AND sport = 'darts'
        """, (match_id,))
        row = cur.fetchone()
        if not row:
            return []
        p1, p2 = row

        def player_wr(name):
            cur.execute("""
                SELECT
                    COUNT(*) FILTER (WHERE winner = %s)::float /
                    NULLIF(COUNT(*), 0)
                FROM matches
                WHERE sport = 'darts' AND status = 'finished'
                  AND (player1 = %s OR player2 = %s)
            """, (name, name, name))
            return cur.fetchone()[0] or 0.5

        p1_wr = player_wr(p1)
        p2_wr = player_wr(p2)
        return [p1_wr, p2_wr, p1_wr - p2_wr]
    finally:
        cur.close()
