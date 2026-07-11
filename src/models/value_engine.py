"""
Strategy engine: value detection + Kelly Criterion staking.
Combines value betting (model vs market) with fractional Kelly sizing.
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
import psycopg2

log = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")


def get_db():
    return psycopg2.connect(DB_URL)


# ── Constants ──────────────────────────────────────────────────────────────────

# Minimum edge required to recommend a bet (protects against noise)
MIN_VALUE_EDGE = 0.03        # 3% edge minimum
# Maximum edge cap — very large edges vs Pinnacle are usually model noise
MAX_VALUE_EDGE = 0.15        # raised from 0.10 — 1m backtest showed edges 10-15% are real, not overfit

# Kelly fraction (use 25% of full Kelly for safety / variance reduction)
KELLY_FRACTION = 0.25
# Max stake per bet as % of bankroll
MAX_STAKE_PCT = 0.03         # 3% max per bet
MIN_STAKE_PCT = 0.005        # 0.5% min per bet

# Minimum odds to bet (avoid -EV juice)
MIN_ODDS        = 1.30
MIN_ODDS_TENNIS = 1.20  # ATP favorites priced 1.2-1.5 are the main value zone
MIN_ODDS_CS2    = 1.4   # CS2 favorites often priced 1.4-2.0
MAX_ODDS        = 6.0   # avoid long shots where model noise dominates

# Minimum calibrated probability to act on — higher for sports with worse calibration
MIN_PROB = {
    "soccer":    0.58,
    "tennis":    0.62,
    "cs2":       0.63,
    "soccer_btts": 0.58,
    "cricket":   0.58,
    "cs2_maps":  0.60,
    "golf":      0.60,
}

MIN_ODDS_CRICKET = 1.50
MIN_ODDS_GOLF    = 1.50
MIN_ODDS_CS2_MAP = 1.40

# ── Market production status (based on 2-year backtest significance testing) ──
# APPROVED  : p<0.05 over 2y unbiased backtest → auto-bet at full Kelly fraction
# PAPER_ONLY: marginal or insufficient evidence → paper trade only, no real money
# DISABLED  : negative edge or no evidence → skip prediction generation entirely
APPROVED_MARKETS   = {"tennis"}
# p=0.0007, +9.68% ROI over 429 bets (8-fold walk-forward)
PAPER_ONLY_MARKETS = {"cs2", "cricket", "cs2_maps", "golf", "soccer", "soccer_btts"}
# soccer re-enabled: Config E 1m backtest shows O/U +29.7% ROI p=0.011, H2H +21.9% combined p=0.004
DISABLED_MARKETS   = set()
# all markets paper-traded until live sample accumulates

# Sharp books used exclusively for vig-removal / edge calculation
SHARP_BOOKS = {"pinnacle", "betfair_ex_eu", "matchbook"}

# Betfair Exchange commission — standard 5% on net winnings
BETFAIR_COMMISSION = 0.05


def _commission_adj(odds: float, edge: float) -> tuple[float, float]:
    """Return (effective_odds, commission_adjusted_edge) for Betfair bets."""
    eff = 1.0 + (odds - 1.0) * (1.0 - BETFAIR_COMMISSION)
    adj_edge = edge - (1.0 / eff - 1.0 / odds)   # reduction in edge due to commission
    return round(eff, 4), round(adj_edge, 6)


# ── Value Detection ─────────────────────────────────────────────────────────────

def implied_prob(odds: float) -> float:
    """Convert decimal odds to implied probability (no vig removal)."""
    return 1.0 / odds if odds > 0 else 0.0


def remove_vig(probs: list[float]) -> list[float]:
    """Remove bookmaker margin by normalising implied probs."""
    total = sum(probs)
    if total <= 0:
        return probs
    return [p / total for p in probs]


def compute_edge(model_prob: float, market_prob: float) -> float:
    """Value edge = model probability - market implied probability (vig-removed)."""
    return model_prob - market_prob


def kelly_stake(prob: float, odds: float, fraction: float = KELLY_FRACTION) -> float:
    """
    Fractional Kelly criterion.
    f* = fraction * (bp - q) / b
    b = decimal_odds - 1, p = win_prob, q = 1 - p
    Returns stake as fraction of bankroll (0-1).
    """
    b = odds - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - prob
    kelly = fraction * (b * prob - q) / b
    return max(0.0, min(kelly, MAX_STAKE_PCT))


def confidence_label(edge: float, kelly: float) -> str:
    if edge >= 0.12 and kelly >= 0.02:
        return "HIGH"
    elif edge >= 0.07 and kelly >= 0.01:
        return "MEDIUM"
    elif edge >= MIN_VALUE_EDGE:
        return "LOW"
    return "NONE"


# ── Best Odds Finder ────────────────────────────────────────────────────────────

def get_best_odds(match_id: str, selection: str, conn) -> tuple[float, str]:
    """Find the best available odds for a selection across all bookmakers."""
    cur = conn.cursor()
    cur.execute("""
        SELECT bookmaker, odds FROM odds
        WHERE match_id = %s AND selection = %s
          AND recorded_at > NOW() - INTERVAL '6 hours'
        ORDER BY odds DESC
        LIMIT 1
    """, (match_id, selection))
    row = cur.fetchone()
    cur.close()
    if row:
        return float(row[1]), row[0]
    return 0.0, ""


def get_all_odds_for_match(match_id: str, conn) -> pd.DataFrame:
    """Get all odds for a match to calculate vig-removed probs."""
    cur = conn.cursor()
    cur.execute("""
        SELECT bookmaker, market, selection, MAX(odds) as best_odds
        FROM odds
        WHERE match_id = %s AND recorded_at > NOW() - INTERVAL '6 hours'
        GROUP BY bookmaker, market, selection
    """, (match_id,))
    rows = cur.fetchall()
    cur.close()
    df = pd.DataFrame(rows, columns=["bookmaker", "market", "selection", "odds"])
    if not df.empty:
        df["odds"] = df["odds"].astype(float)
    return df


# ── Soccer Value Analysis ───────────────────────────────────────────────────────

def _sharp_reference_prob(h2h_rows: pd.DataFrame, label: str,
                           fallback_odds: float) -> float:
    """
    Compute vig-removed probability using only sharp books (Pinnacle, Betfair, Matchbook).
    Falls back to all-books vig removal if no sharp lines available.
    """
    sharp_rows = h2h_rows[h2h_rows["bookmaker"].isin(SHARP_BOOKS)]
    ref_rows = sharp_rows if not sharp_rows.empty else h2h_rows

    grouped = ref_rows.groupby("selection")["odds"].max()
    if grouped.empty:
        return implied_prob(fallback_odds)

    vig_probs = dict(zip(grouped.index, remove_vig(grouped.values.tolist())))

    # Exact match first
    if label in vig_probs:
        return vig_probs[label]

    # Partial match by label substring
    label_l = label.lower()
    for sel, prob in vig_probs.items():
        if label_l in sel.lower() or sel.lower() in label_l:
            return prob

    return implied_prob(fallback_odds)


def _find_selection_odds(h2h_rows: pd.DataFrame, label: str,
                         team_name: str) -> tuple[float, str]:
    """Find best odds from ANY book for a given selection, with fuzzy team name matching."""
    sel_rows = h2h_rows[h2h_rows["selection"] == label]
    if sel_rows.empty and team_name:
        words = [w for w in team_name.split() if len(w) >= 4]
        for word in sorted(words, key=len, reverse=True):
            sel_rows = h2h_rows[h2h_rows["selection"].str.contains(
                word, case=False, na=False, regex=False
            )]
            if not sel_rows.empty:
                break
    if sel_rows.empty:
        return 0.0, ""
    best_row = sel_rows.loc[sel_rows["odds"].idxmax()]
    return float(best_row["odds"]), best_row["bookmaker"]


def analyse_soccer_match(match_id: str, home: str, away: str,
                          model_probs: np.ndarray, conn) -> list[dict]:
    """
    model_probs: [away_prob, draw_prob, home_prob] (class order from trainer)
    Edge is computed vs Pinnacle vig-removed probability (sharp reference).
    Best available odds come from any book including soft books.
    """
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    h2h_rows = odds_df[odds_df["market"] == "h2h"]
    if h2h_rows.empty:
        return []

    selections = {
        "home": (home,  model_probs[2], home),
        "draw": ("Draw", model_probs[1], None),
        "away": (away,  model_probs[0], away),
    }

    opportunities = []

    for outcome, (label, model_p, team_name) in selections.items():
        if model_p < MIN_PROB.get("soccer", 0.60):
            continue

        # Best betting odds from any book
        best_odds, best_book = _find_selection_odds(h2h_rows, label, team_name)
        if not (MIN_ODDS <= best_odds <= MAX_ODDS):
            continue

        # Sharp-book vig-removed probability as edge reference
        sharp_ref = _sharp_reference_prob(h2h_rows, label, best_odds)

        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        opportunities.append({
            "match_id": match_id,
            "sport": "soccer",
            "selection": label,
            "predicted_prob": round(model_p, 6),
            "implied_prob": round(sharp_ref, 6),
            "value_edge": round(edge, 6),
            "best_odds": round(best_odds, 4),
            "bookmaker": best_book,
            "kelly_fraction": round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence": confidence_label(edge, stake),
            "market_status": "paper_only",  # soccer p=0.306 over 2y, not yet significant
        })

    return opportunities


# ── Soccer O/U Value Analysis ───────────────────────────────────────────────────

MIN_PROB_OU = 0.60
MIN_EDGE_OU = 0.03
MAX_EDGE_OU = 0.12


def analyse_soccer_ou_match(match_id: str, home: str, away: str,
                             ou_probs: np.ndarray, conn) -> list[dict]:
    """ou_probs: [under_prob, over_prob] from the binary OU model."""
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    totals_rows = odds_df[odds_df["market"] == "totals"]
    if totals_rows.empty:
        return []

    opportunities = []
    candidates = [
        ("over",  float(ou_probs[1]), "Over"),
        ("under", float(ou_probs[0]), "Under"),
    ]

    for outcome, model_p, label in candidates:
        if model_p < MIN_PROB_OU:
            continue

        sel_rows = totals_rows[totals_rows["selection"] == label]
        if sel_rows.empty:
            continue

        best_odds = float(sel_rows["odds"].max())
        if not (MIN_ODDS <= best_odds <= MAX_ODDS):
            continue

        # Vig-remove totals using sharp books
        sharp_rows = totals_rows[totals_rows["bookmaker"].isin(SHARP_BOOKS)]
        ref_rows = sharp_rows if not sharp_rows.empty else totals_rows
        grouped = ref_rows.groupby("selection")["odds"].max()
        if len(grouped) < 2:
            continue
        vig_probs = dict(zip(grouped.index, remove_vig(grouped.values.tolist())))
        sharp_ref = vig_probs.get(label, implied_prob(best_odds))

        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_EDGE_OU <= edge <= MAX_EDGE_OU):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        best_book = sel_rows.loc[sel_rows["odds"].idxmax(), "bookmaker"]
        opportunities.append({
            "match_id":              match_id,
            "sport":                 "soccer",
            "selection":             label,
            "predicted_prob":        round(model_p, 6),
            "implied_prob":          round(sharp_ref, 6),
            "value_edge":            round(edge, 6),
            "best_odds":             round(best_odds, 4),
            "bookmaker":             best_book,
            "kelly_fraction":        round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence":            confidence_label(edge, stake),
            "market_status":         "paper_only",
            "home_team":             home,
            "away_team":             away,
            "market":                "ou25",
        })

    return opportunities


# ── Tennis Value Analysis ───────────────────────────────────────────────────────

def analyse_tennis_match(match_id: str, p1: str, p2: str,
                          p1_win_prob: float, conn) -> list[dict]:
    """Binary: p1 win probability from model."""
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    opportunities = []
    probs = {"p1": p1_win_prob, "p2": 1 - p1_win_prob}
    names = {"p1": p1, "p2": p2}

    for key, model_p in probs.items():
        if model_p < MIN_PROB.get("tennis", 0.60):
            continue

        player = names[key]
        h2h_rows = odds_df[odds_df["market"] == "h2h"]

        # Best odds from any book
        best_odds, best_book = _find_selection_odds(h2h_rows, player, player)
        if not (MIN_ODDS_TENNIS <= best_odds <= MAX_ODDS):
            continue

        # Sharp-book vig-removed reference probability
        sharp_ref = _sharp_reference_prob(h2h_rows, player, best_odds)

        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        eff_odds, comm_edge = _commission_adj(best_odds, edge)

        opportunities.append({
            "match_id": match_id,
            "sport": "tennis",
            "selection": player,
            "predicted_prob": round(model_p, 6),
            "implied_prob": round(sharp_ref, 6),
            "value_edge": round(edge, 6),
            "best_odds": round(best_odds, 4),
            "bookmaker": best_book,
            "kelly_fraction": round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence": confidence_label(edge, stake),
            "market_status": "approved",  # p=0.014, +6.9% ROI over 278 debiased bets (2y)
            "effective_odds": eff_odds,
            "commission_adj_edge": comm_edge,
        })

    return opportunities


# ── CS2 Value Analysis ─────────────────────────────────────────────────────────

def analyse_cs2_match(match_id: str, t1: str, t2: str,
                      t1_win_prob: float, conn) -> list[dict]:
    """Binary: t1 win probability from model. Mirrors analyse_tennis_match."""
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    opportunities = []
    probs = {"t1": t1_win_prob, "t2": 1 - t1_win_prob}
    names = {"t1": t1, "t2": t2}

    for key, model_p in probs.items():
        if model_p < MIN_PROB.get("cs2", 0.60):
            continue

        team = names[key]
        h2h_rows = odds_df[odds_df["market"] == "h2h"]

        best_odds, best_book = _find_selection_odds(h2h_rows, team, team)
        if not (MIN_ODDS_CS2 <= best_odds <= MAX_ODDS):
            continue

        sharp_ref = _sharp_reference_prob(h2h_rows, team, best_odds)

        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        eff_odds, comm_edge = _commission_adj(best_odds, edge)
        opportunities.append({
            "match_id": match_id,
            "sport": "cs2",
            "selection": team,
            "predicted_prob": round(model_p, 6),
            "implied_prob": round(sharp_ref, 6),
            "value_edge": round(edge, 6),
            "best_odds": round(best_odds, 4),
            "bookmaker": best_book,
            "kelly_fraction": round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence": confidence_label(edge, stake),
            "market_status": "paper_only",  # accumulating live bets, revisit at n≥50
            "effective_odds": eff_odds,
            "commission_adj_edge": comm_edge,
        })

    return opportunities


# ── Cricket Value Analysis ─────────────────────────────────────────────────────

def analyse_cricket_match(match_id: str, home: str, away: str,
                           home_win_prob: float, conn) -> list[dict]:
    """
    Binary H2H cricket prediction. home_win_prob from model.
    Uses h2h market odds from Odds API cricket events.
    """
    if "cricket" in DISABLED_MARKETS:
        return []
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    h2h_rows = odds_df[odds_df["market"] == "h2h"]
    if h2h_rows.empty:
        return []

    opportunities = []
    probs = {"home": home_win_prob, "away": 1 - home_win_prob}
    names = {"home": home, "away": away}

    for key, model_p in probs.items():
        if model_p < MIN_PROB.get("cricket", 0.58):
            continue

        team = names[key]
        best_odds, best_book = _find_selection_odds(h2h_rows, team, team)
        if not (MIN_ODDS_CRICKET <= best_odds <= MAX_ODDS):
            continue

        sharp_ref = _sharp_reference_prob(h2h_rows, team, best_odds)
        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        market_status = "approved" if "cricket" in APPROVED_MARKETS else "paper_only"
        eff_odds, adj_edge = _commission_adj(best_odds, edge)
        opportunities.append({
            "match_id":             match_id,
            "sport":                "cricket",
            "selection":            team,
            "predicted_prob":       round(model_p, 6),
            "implied_prob":         round(sharp_ref, 6),
            "value_edge":           round(edge, 6),
            "best_odds":            round(best_odds, 4),
            "effective_odds":       eff_odds,
            "commission_adj_edge":  adj_edge,
            "bookmaker":            best_book,
            "kelly_fraction":       round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence":           confidence_label(edge, stake),
            "market_status":        market_status,
        })

    return opportunities


# ── CS2 Map Value Analysis ─────────────────────────────────────────────────────

def analyse_cs2_map(map_match_id: str, t1: str, t2: str,
                    t1_win_prob: float, conn) -> list[dict]:
    """
    Binary H2H for a single CS2 map (individual map winner market).
    map_match_id is the match_id for the map-level odds entry.
    """
    if "cs2_maps" in DISABLED_MARKETS:
        return []
    odds_df = get_all_odds_for_match(map_match_id, conn)
    if odds_df.empty:
        return []

    h2h_rows = odds_df[odds_df["market"] == "h2h"]
    if h2h_rows.empty:
        return []

    opportunities = []
    probs = {"t1": t1_win_prob, "t2": 1 - t1_win_prob}
    names = {"t1": t1, "t2": t2}

    for key, model_p in probs.items():
        if model_p < MIN_PROB.get("cs2_maps", 0.60):
            continue

        team = names[key]
        best_odds, best_book = _find_selection_odds(h2h_rows, team, team)
        if not (MIN_ODDS_CS2_MAP <= best_odds <= MAX_ODDS):
            continue

        sharp_ref = _sharp_reference_prob(h2h_rows, team, best_odds)
        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        market_status = "approved" if "cs2_maps" in APPROVED_MARKETS else "paper_only"
        eff_odds, adj_edge = _commission_adj(best_odds, edge)
        opportunities.append({
            "match_id":             map_match_id,
            "sport":                "cs2_maps",
            "selection":            team,
            "predicted_prob":       round(model_p, 6),
            "implied_prob":         round(sharp_ref, 6),
            "value_edge":           round(edge, 6),
            "best_odds":            round(best_odds, 4),
            "effective_odds":       eff_odds,
            "commission_adj_edge":  adj_edge,
            "bookmaker":            best_book,
            "kelly_fraction":       round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence":           confidence_label(edge, stake),
            "market_status":        market_status,
        })

    return opportunities


# ── Golf Value Analysis ────────────────────────────────────────────────────────

def analyse_golf_match(match_id: str, p1: str, p2: str,
                       p1_win_prob: float, conn) -> list[dict]:
    """
    Binary H2H golf matchup prediction. p1_win_prob from model.
    Looks for h2h market odds in the odds table (Betfair or Odds API golf markets).
    """
    if "golf" in DISABLED_MARKETS:
        return []
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    h2h_rows = odds_df[odds_df["market"] == "h2h"]
    if h2h_rows.empty:
        return []

    opportunities = []
    probs = {"p1": p1_win_prob, "p2": 1 - p1_win_prob}
    names = {"p1": p1, "p2": p2}

    for key, model_p in probs.items():
        if model_p < MIN_PROB.get("golf", 0.60):
            continue

        player = names[key]
        best_odds, best_book = _find_selection_odds(h2h_rows, player, player)
        if not (MIN_ODDS_GOLF <= best_odds <= MAX_ODDS):
            continue

        sharp_ref = _sharp_reference_prob(h2h_rows, player, best_odds)
        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        market_status = "approved" if "golf" in APPROVED_MARKETS else "paper_only"
        eff_odds, adj_edge = _commission_adj(best_odds, edge)
        opportunities.append({
            "match_id":             match_id,
            "sport":                "golf",
            "selection":            player,
            "predicted_prob":       round(model_p, 6),
            "implied_prob":         round(sharp_ref, 6),
            "value_edge":           round(edge, 6),
            "best_odds":            round(best_odds, 4),
            "effective_odds":       eff_odds,
            "commission_adj_edge":  adj_edge,
            "bookmaker":            best_book,
            "kelly_fraction":       round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence":           confidence_label(edge, stake),
            "market_status":        market_status,
        })

    return opportunities


# ── BTTS Value Analysis ─────────────────────────────────────────────────────────

def analyse_btts_match(match_id: str, home: str, away: str,
                       btts_prob: float, conn) -> list[dict]:
    """Binary: probability that both teams score. Uses both_teams_to_score market."""
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []

    btts_rows = odds_df[odds_df["market"] == "both_teams_to_score"]
    if btts_rows.empty:
        return []

    opportunities = []
    candidates = {
        "Yes": btts_prob,
        "No":  1.0 - btts_prob,
    }

    for selection, model_p in candidates.items():
        if model_p < MIN_PROB.get("soccer_btts", 0.60):
            continue

        best_odds, best_book = _find_selection_odds(btts_rows, selection, selection)
        if not (MIN_ODDS <= best_odds <= MAX_ODDS):
            continue

        sharp_ref = _sharp_reference_prob(btts_rows, selection, best_odds)
        edge = compute_edge(model_p, sharp_ref)
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue

        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        opportunities.append({
            "match_id": match_id,
            "sport": "soccer",
            "selection": f"btts_{selection.lower()}",
            "predicted_prob": round(model_p, 6),
            "implied_prob": round(sharp_ref, 6),
            "value_edge": round(edge, 6),
            "best_odds": round(best_odds, 4),
            "bookmaker": best_book,
            "kelly_fraction": round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence": confidence_label(edge, stake),
        })

    return opportunities


# ── Prediction Pipeline ─────────────────────────────────────────────────────────

def run_predictions():
    """
    Load latest models, score upcoming matches, detect value bets, save predictions.
    Uses per-league models when available, falls back to combined soccer model.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from src.models.trainer import BettingModel, LEAGUE_MODEL_NAMES
    from src.models.features import (build_soccer_features, build_tennis_features,
                                      build_cs2_features, build_btts_features,
                                      build_cricket_features, build_cs2_map_features,
                                      build_golf_features)

    log.info("=== Running prediction pipeline ===")
    conn = get_db()
    cur = conn.cursor()

    soccer_model  = BettingModel.load("soccer")  # combined fallback
    soccer_ou_model = BettingModel.load("soccer_ou")
    tennis_model  = BettingModel.load("tennis")
    cs2_model     = BettingModel.load("cs2")
    btts_model    = BettingModel.load("soccer_btts")
    cricket_model = BettingModel.load("cricket")
    cs2_map_model = BettingModel.load("cs2_maps")
    golf_model    = BettingModel.load("golf")

    # Load per-league models
    league_models = {}
    for league_key, model_name in LEAGUE_MODEL_NAMES.items():
        m = BettingModel.load(model_name)
        if m:
            league_models[league_key] = m
            log.info(f"Loaded league model: {model_name}")

    if not soccer_model and not league_models:
        log.warning("No soccer models found — soccer predictions skipped")
    if not tennis_model:
        log.warning("Tennis model not found — tennis predictions skipped")
    if not cs2_model:
        log.warning("CS2 model not found — CS2 predictions skipped")

    all_opps = []

    # ── Soccer Predictions ──
    if "soccer" in DISABLED_MARKETS:
        log.info("Soccer disabled — skipping")
    elif soccer_model or league_models:
        cur.execute("""
            SELECT match_id, home_team, away_team, league, match_date
            FROM matches
            WHERE sport = 'soccer' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '3 days'
        """)
        upcoming_soccer = cur.fetchall()
        log.info(f"Scoring {len(upcoming_soccer)} upcoming soccer matches")

        # Build features using recent history + upcoming
        cur.execute("""
            SELECT match_id, home_team, away_team, league, match_date,
                   home_score, away_score, home_shots_on_target, away_shots_on_target,
                   home_shots, away_shots, home_corners, away_corners,
                   home_yellows, away_yellows, home_reds, away_reds
            FROM matches WHERE sport = 'soccer' AND status = 'finished'
            ORDER BY match_date DESC LIMIT 3000
        """)
        hist_rows = cur.fetchall()
        hist_df = pd.DataFrame(hist_rows, columns=[
            "match_id","home_team","away_team","league","match_date",
            "home_score","away_score","home_shots_on_target","away_shots_on_target",
            "home_shots","away_shots","home_corners","away_corners",
            "home_yellows","away_yellows","home_reds","away_reds",
        ])

        for row in upcoming_soccer:
            match_id, home, away, league, match_date = row
            try:
                # Select the best available model for this league
                active_model = league_models.get(league, soccer_model)
                if active_model is None:
                    continue

                dummy = pd.DataFrame([{
                    "match_id": match_id, "home_team": home, "away_team": away,
                    "league": league, "match_date": match_date,
                    "home_score": 0, "away_score": 0,
                    "home_shots_on_target": None, "away_shots_on_target": None,
                    "home_shots": None, "away_shots": None,
                    "home_corners": None, "away_corners": None,
                    "home_yellows": None, "away_yellows": None,
                    "home_reds": None, "away_reds": None,
                }])
                combined = pd.concat([hist_df, dummy], ignore_index=True)
                feats = build_soccer_features(combined)
                row_feat = feats[feats["match_id"] == match_id]
                if row_feat.empty:
                    continue

                proba = active_model.predict_proba(row_feat)
                opps = analyse_soccer_match(match_id, home, away, proba[0], conn)
                all_opps.extend(opps)

                # O/U scoring
                if soccer_ou_model:
                    ou_proba = soccer_ou_model.predict_proba(row_feat)
                    ou_opps = analyse_soccer_ou_match(match_id, home, away, ou_proba[0], conn)
                    all_opps.extend(ou_opps)

            except Exception as e:
                log.error(f"Soccer prediction error for {match_id}: {e}")

    # ── Tennis Predictions ──
    if tennis_model:
        cur.execute("""
            SELECT match_id, player1, player2, league, match_date
            FROM matches
            WHERE sport = 'tennis' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '3 days'
        """)
        upcoming_tennis = cur.fetchall()
        log.info(f"Scoring {len(upcoming_tennis)} upcoming tennis matches")

        cur.execute("""
            SELECT match_id, player1, player2, league, match_date, winner
            FROM matches WHERE sport = 'tennis' AND status = 'finished'
            ORDER BY match_date DESC LIMIT 10000
        """)
        hist_rows = cur.fetchall()
        hist_df = pd.DataFrame(hist_rows, columns=["match_id","player1","player2","league","match_date","winner"])
        # Add placeholder columns for the new feature builder
        for col in ["p1_rank","p2_rank","p1_sets_won","p2_sets_won"]:
            hist_df[col] = None
        hist_df["target"] = 1

        for row in upcoming_tennis:
            match_id, p1, p2, league, match_date = row
            try:
                dummy = pd.DataFrame([{
                    "match_id": match_id, "player1": p1, "player2": p2,
                    "league": league, "match_date": match_date, "winner": p1,
                    "target": 1, "p1_rank": None, "p2_rank": None,
                    "p1_sets_won": 0, "p2_sets_won": 0,
                }])
                combined = pd.concat([hist_df, dummy], ignore_index=True)
                feats = build_tennis_features(combined)
                row_feat = feats[feats["match_id"] == match_id]
                if row_feat.empty:
                    continue

                proba = tennis_model.predict_proba(row_feat)
                # Apply T=4.0 temperature scaling (same as backtest simulate_tennis).
                # Raw XGBoost probs are overconfident (0.95+); T=4.0 brings them to
                # a realistic 0.60-0.85 range so the edge filter works correctly.
                _raw = float(np.clip(proba[0][1], 1e-7, 1 - 1e-7))
                _logit = np.log(_raw / (1 - _raw))
                p1_prob = float(1.0 / (1.0 + np.exp(-_logit / 4.0)))
                opps = analyse_tennis_match(match_id, p1, p2, p1_prob, conn)
                all_opps.extend(opps)
            except Exception as e:
                log.error(f"Tennis prediction error for {match_id}: {e}")

    # ── CS2 Predictions ──
    if cs2_model:
        cur.execute("""
            SELECT match_id, player1, player2, league, match_date
            FROM matches
            WHERE sport = 'cs2' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '3 days'
        """)
        upcoming_cs2 = cur.fetchall()
        log.info(f"Scoring {len(upcoming_cs2)} upcoming CS2 matches")

        cur.execute("""
            SELECT match_id, player1, player2, league, match_date, winner
            FROM matches WHERE sport = 'cs2' AND status = 'finished'
            ORDER BY match_date DESC LIMIT 5000
        """)
        hist_rows = cur.fetchall()
        hist_df = pd.DataFrame(hist_rows, columns=[
            "match_id", "player1", "player2", "league", "match_date", "winner"
        ])
        hist_df["target"] = 1  # player1 = winner in normalised data

        for row in upcoming_cs2:
            match_id, t1, t2, league, match_date = row
            try:
                dummy = pd.DataFrame([{
                    "match_id": match_id, "player1": t1, "player2": t2,
                    "league": league, "match_date": match_date, "winner": t1,
                    "target": 1,
                }])
                combined = pd.concat([hist_df, dummy], ignore_index=True)
                feats = build_cs2_features(combined)
                row_feat = feats[feats["match_id"] == match_id]
                if row_feat.empty:
                    continue

                proba = cs2_model.predict_proba(row_feat)
                t1_prob = float(proba[0][1])
                opps = analyse_cs2_match(match_id, t1, t2, t1_prob, conn)
                all_opps.extend(opps)
            except Exception as e:
                log.error(f"CS2 prediction error for {match_id}: {e}")

    # ── Cricket Predictions ──
    if cricket_model and "cricket" not in DISABLED_MARKETS:
        cur.execute("""
            SELECT match_id, home_team, away_team, league, match_date
            FROM matches
            WHERE sport = 'cricket' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '3 days'
        """)
        upcoming_cricket = cur.fetchall()
        log.info(f"Scoring {len(upcoming_cricket)} upcoming cricket matches")

        cur.execute("""
            SELECT match_id, home_team, away_team, league, match_date,
                   winner, toss_winner, toss_decision, venue
            FROM matches WHERE sport = 'cricket' AND status = 'finished'
            ORDER BY match_date DESC LIMIT 5000
        """)
        hist_rows = cur.fetchall()
        hist_df = pd.DataFrame(hist_rows,
                               columns=["match_id","home_team","away_team","league",
                                        "match_date","winner","toss_winner","toss_decision","venue"])
        hist_df["target"] = (hist_df["winner"] == hist_df["home_team"]).astype(int)

        for row in upcoming_cricket:
            match_id, home, away, league, match_date = row
            try:
                dummy = pd.DataFrame([{
                    "match_id": match_id, "home_team": home, "away_team": away,
                    "league": league, "match_date": match_date, "winner": home,
                    "toss_winner": None, "toss_decision": None, "venue": None,
                    "target": 1,
                }])
                combined = pd.concat([hist_df, dummy], ignore_index=True)
                feats = build_cricket_features(combined)
                row_feat = feats[feats["match_id"] == match_id]
                if row_feat.empty:
                    continue
                proba = cricket_model.predict_proba(row_feat)
                home_prob = float(proba[0][1])
                opps = analyse_cricket_match(match_id, home, away, home_prob, conn)
                all_opps.extend(opps)
            except Exception as e:
                log.error(f"Cricket prediction error for {match_id}: {e}")

    # ── CS2 Map Predictions ──
    if cs2_map_model and "cs2_maps" not in DISABLED_MARKETS:
        # Upcoming CS2 matches where we can predict individual map winners
        cur.execute("""
            SELECT DISTINCT m.match_id, m.player1, m.player2, m.match_date
            FROM matches m
            WHERE m.sport = 'cs2' AND m.status = 'upcoming'
              AND m.match_date > NOW() AND m.match_date < NOW() + INTERVAL '2 days'
        """)
        upcoming_cs2 = cur.fetchall()

        cur.execute("""
            SELECT match_id, map_number, map_name, team1, team2,
                   team1_score, team2_score, winner, match_date
            FROM cs2_maps
            WHERE winner IS NOT NULL
            ORDER BY match_date, match_id, map_number
        """)
        map_hist_rows = cur.fetchall()
        map_hist_cols = ["match_id","map_number","map_name","team1","team2",
                         "team1_score","team2_score","winner","match_date"]
        map_hist_df = pd.DataFrame(map_hist_rows, columns=map_hist_cols)
        if not map_hist_df.empty:
            swap = map_hist_df["winner"] == map_hist_df["team2"]
            map_hist_df.loc[swap, ["team1","team2"]] = \
                map_hist_df.loc[swap, ["team2","team1"]].values
            map_hist_df["target"] = 1
            map_hist_df["map_match_id"] = (map_hist_df["match_id"] + "_map"
                                            + map_hist_df["map_number"].astype(str))

        for row in upcoming_cs2:
            match_id, t1, t2, match_date = row
            # Predict map 1 winner (most likely map to be bet on pre-match)
            for map_num, map_name in enumerate(["Inferno", "Mirage", "Nuke"], start=1):
                map_match_id = f"{match_id}_map{map_num}"
                try:
                    dummy = pd.DataFrame([{
                        "match_id": map_match_id, "map_number": map_num,
                        "map_name": map_name, "team1": t1, "team2": t2,
                        "team1_score": None, "team2_score": None,
                        "winner": t1, "match_date": match_date,
                        "target": 1, "map_match_id": map_match_id,
                    }])
                    if not map_hist_df.empty:
                        combined = pd.concat([map_hist_df, dummy], ignore_index=True)
                    else:
                        combined = dummy
                    feats = build_cs2_map_features(combined)
                    row_feat = feats[feats["match_id"] == map_match_id]
                    if row_feat.empty:
                        continue
                    proba = cs2_map_model.predict_proba(row_feat)
                    t1_prob = float(proba[0][1])
                    opps = analyse_cs2_map(map_match_id, t1, t2, t1_prob, conn)
                    all_opps.extend(opps)
                    break  # Only predict map 1 unless odds are available for others
                except Exception as e:
                    log.error(f"CS2 map prediction error for {map_match_id}: {e}")

    # ── Golf Predictions ──
    if golf_model and "golf" not in DISABLED_MARKETS:
        cur.execute("""
            SELECT match_id, player1, player2, league, match_date
            FROM matches
            WHERE sport = 'golf' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
        """)
        upcoming_golf = cur.fetchall()
        log.info(f"Scoring {len(upcoming_golf)} upcoming golf matchups")

        cur.execute("""
            SELECT match_id, player1, player2, league, match_date, winner
            FROM matches WHERE sport = 'golf' AND status = 'finished'
            ORDER BY match_date DESC LIMIT 10000
        """)
        hist_rows = cur.fetchall()
        golf_hist_df = pd.DataFrame(hist_rows,
                                    columns=["match_id","player1","player2","league",
                                             "match_date","winner"])
        if not golf_hist_df.empty:
            swap = golf_hist_df["winner"] == golf_hist_df["player2"]
            golf_hist_df.loc[swap, ["player1","player2"]] = \
                golf_hist_df.loc[swap, ["player2","player1"]].values
        golf_hist_df["target"] = 1

        for row in upcoming_golf:
            match_id, p1, p2, league, match_date = row
            try:
                dummy = pd.DataFrame([{
                    "match_id": match_id, "player1": p1, "player2": p2,
                    "league": league, "match_date": match_date,
                    "winner": p1, "target": 1,
                }])
                combined = pd.concat([golf_hist_df, dummy], ignore_index=True)
                feats = build_golf_features(combined)
                row_feat = feats[feats["match_id"] == match_id]
                if row_feat.empty:
                    continue
                proba = golf_model.predict_proba(row_feat)
                # Golf probs are generally closer to 50/50 — no temperature scaling needed
                p1_prob = float(proba[0][1])
                opps = analyse_golf_match(match_id, p1, p2, p1_prob, conn)
                all_opps.extend(opps)
            except Exception as e:
                log.error(f"Golf prediction error for {match_id}: {e}")

    # ── Save predictions ──
    if all_opps:
        model_version_map = {
            "tennis":   tennis_model.version  if tennis_model  else "unknown",
            "cs2":      cs2_model.version     if cs2_model     else "unknown",
            "cricket":  cricket_model.version if cricket_model else "unknown",
            "cs2_maps": cs2_map_model.version if cs2_map_model else "unknown",
            "golf":     golf_model.version    if golf_model    else "unknown",
        }
        for opp in all_opps:
            cur.execute("""
                INSERT INTO predictions (match_id, sport, model_version, selection,
                    predicted_prob, implied_prob, value_edge, best_odds, bookmaker,
                    kelly_fraction, recommended_stake_pct, confidence, market_status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                opp["match_id"], opp["sport"],
                model_version_map.get(opp["sport"],
                    soccer_model.version if soccer_model else "unknown"),
                opp["selection"], opp["predicted_prob"], opp["implied_prob"],
                opp["value_edge"], opp["best_odds"], opp["bookmaker"],
                opp["kelly_fraction"], opp["recommended_stake_pct"], opp["confidence"],
                opp.get("market_status", "paper_only"),
            ))

        conn.commit()
        log.info(f"Saved {len(all_opps)} value bet predictions")

        # Summary
        high = [o for o in all_opps if o["confidence"] == "HIGH"]
        med = [o for o in all_opps if o["confidence"] == "MEDIUM"]
        log.info(f"Confidence: HIGH={len(high)}, MEDIUM={len(med)}, LOW={len(all_opps)-len(high)-len(med)}")
    else:
        log.info("No value bets found today")

    cur.close()
    conn.close()
    log.info("=== Prediction pipeline complete ===")


if __name__ == "__main__":
    run_predictions()
