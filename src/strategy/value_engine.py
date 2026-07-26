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
# Minimum model AUC to bet a market/league. Below this the model has no
# demonstrated skill (~coin-flip), so its 'edges' are noise. Data-driven from
# model_runs (auto-adapts on retrain); excludes weak soccer leagues such as
# championship/serie_b/bundesliga2/league_one (AUC < 0.62).
MIN_BET_AUC = float(os.getenv('MIN_BET_AUC', '0.62'))
# Tennis temperature scaling. Model output is already calibrated, so this is
# a softening knob, not a calibration fix. Configurable so it stays in sync
# with the backtest (which validates the chosen value). 1.0 = use calibrated
# probability as-is.
TENNIS_TEMP = float(os.getenv('TENNIS_TEMP', '1.0'))  # validated: Brier 0.184/ECE 3.6% vs 0.220/14.6% at T=4
# Maximum edge cap — very large edges vs Pinnacle are usually model noise
MAX_VALUE_EDGE = 0.15        # raised from 0.10 — 1m backtest showed edges 10-15% are real, not overfit

# Kelly fraction (use 25% of full Kelly for safety / variance reduction)
KELLY_FRACTION = 0.25  # quarter-Kelly: consensus is 1/4-1/2 (~75% of growth at ~50% variance); full Kelly over-bets since true edge is unknown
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
    "soccer":         0.58,
    "tennis":         0.62,
    "cs2":            0.63,
    "soccer_btts":    0.58,
    "cricket":        0.58,
    "cs2_maps":       0.60,
    "golf":           0.60,
    "mma":            0.60,
    "darts":          0.60,
    "asian_handicap": 0.52,
    "corners_ou":     0.55,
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
PAPER_ONLY_MARKETS = {"cs2", "cricket", "cs2_maps", "golf", "soccer", "soccer_btts", "mma", "darts", "asian_handicap", "corners_ou"}
# soccer re-enabled: Config E 1m backtest shows O/U +29.7% ROI p=0.011, H2H +21.9% combined p=0.004
DISABLED_MARKETS   = {"soccer_btts", "soccer_ou", "cs2", "cs2_maps", "set_betting", "number_of_sets", "cricket"}  # cricket paused 2026-07-11: CLV -6.68pct + neg ROI on 17 bets (wrong side of close)  # soccer_ou/btts coin-flip; cs2 no market; set_betting losing + illiquid CLV (unvalidatable)
# all markets paper-traded until live sample accumulates

# Sharp books used exclusively for vig-removal / edge calculation
SHARP_BOOKS = {"pinnacle", "betfair_ex_eu", "matchbook"}

# Betfair Exchange commission — standard 5% on net winnings
BETFAIR_COMMISSION = 0.05
# Betfair "Expert Fee" (replaced the Premium Charge, Jan 2025): a portfolio-level
# tax on consistent winners, tiered up to 40% of profits. Any real long-run edge
# eventually pays it, so project net ROI with it. Per-bet edge detection still uses
# commission only; this haircuts realised PROFIT in reporting.
BETFAIR_EXPERT_FEE = float(os.getenv("BETFAIR_EXPERT_FEE", "0.40"))


def net_of_expert_fee(gross_profit: float) -> float:
    """Apply the Betfair Expert Fee to net positive profit (no fee on losses)."""
    return gross_profit * (1.0 - BETFAIR_EXPERT_FEE) if gross_profit > 0 else gross_profit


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


def vig_removed_probs(odds_list: list[float]) -> list[float]:
    """Decimal odds for a market's outcomes -> vig-removed probabilities.

    Converts each price to its implied probability (1/odds) FIRST, then
    normalises. Passing raw odds straight into remove_vig inverts favourite
    and underdog (1.30 and 4.20 would normalise to 0.24 / 0.76).
    """
    return remove_vig([implied_prob(o) for o in odds_list])


# Benter's lesson: a sharp market price carries information the model lacks, so the
# best estimate blends the model toward the vig-removed market consensus rather than
# treating the market purely as a target. Safe-direction (shrinks overconfident
# edges) and conservative. MARKET_BLEND_WEIGHT = how much to trust the MARKET; tune
# via CLV once enough settled bets accumulate (0 disables, = model only).
MARKET_BLEND_WEIGHT = float(os.getenv("MARKET_BLEND_WEIGHT", "0.40"))


def _market_anchor(model_prob: float, market_prob: float) -> float:
    """Blend model probability toward the sharp market (the market as a feature).

    Guard: an implausibly large raw disagreement (> MAX_VALUE_EDGE) usually means
    model error, not edge — leave it unblended so the MAX-edge cap still rejects it
    rather than letting the blend shrink it into the bettable range.
    """
    if abs(model_prob - market_prob) > MAX_VALUE_EDGE:
        return model_prob
    w = MARKET_BLEND_WEIGHT
    return (1.0 - w) * model_prob + w * market_prob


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
    """Best odds for a selection from the most recent odds snapshot only.

    Reads only the latest recorded_at for this match (within a 12h freshness
    window) so transient price spikes in older snapshots can't inflate the
    chosen price.
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT bookmaker, odds FROM odds
        WHERE match_id = %s AND selection = %s
          AND recorded_at = (
              SELECT MAX(recorded_at) FROM odds
              WHERE match_id = %s AND recorded_at > NOW() - INTERVAL '12 hours'
          )
        ORDER BY odds DESC
        LIMIT 1
    """, (match_id, selection, match_id))
    row = cur.fetchone()
    cur.close()
    if row:
        return float(row[1]), row[0]
    return 0.0, ""


def get_all_odds_for_match(match_id: str, conn) -> pd.DataFrame:
    """Get all odds for a match from its most recent snapshot only.

    Restricts to the single latest recorded_at (within a 12h freshness window)
    so prices are a coherent point-in-time snapshot rather than a MAX taken
    across multiple snapshots (which biased 'best odds' toward stale spikes).
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT bookmaker, market, selection, MAX(odds) as best_odds
        FROM odds
        WHERE match_id = %s
          AND recorded_at = (
              SELECT MAX(recorded_at) FROM odds
              WHERE match_id = %s AND recorded_at > NOW() - INTERVAL '12 hours'
          )
        GROUP BY bookmaker, market, selection
    """, (match_id, match_id))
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

    vig_probs = dict(zip(grouped.index, vig_removed_probs(grouped.values.tolist())))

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

        model_p = _market_anchor(model_p, sharp_ref)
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
        vig_probs = dict(zip(grouped.index, vig_removed_probs(grouped.values.tolist())))
        sharp_ref = vig_probs.get(label, implied_prob(best_odds))

        model_p = _market_anchor(model_p, sharp_ref)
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

        model_p = _market_anchor(model_p, sharp_ref)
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


# ── Tennis Set-Betting Derivatives ──────────────────────────────────────────────

def _match_to_set_prob(p_match: float, best_of: int = 3) -> float:
    """Invert P(win match) -> per-set win probability s, assuming set independence.

    best-of-3: P = s^2 (3 - 2s);  best-of-5: P = s^3 (1 + 3(1-s) + 6(1-s)^2).
    Monotonic in s, so bisection is exact.
    """
    def pwin(s):
        q = 1 - s
        return s * s * (3 - 2 * s) if best_of == 3 else (s ** 3) * (1 + 3 * q + 6 * q * q)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if pwin(mid) < p_match:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _set_distribution(p_match: float, best_of: int = 3) -> dict:
    """Set-score probabilities from match-win prob. Keys 'p1 X-Y' / 'p2 X-Y'
    (winner-perspective scores) plus 'two_sets'/'three_sets' for best-of-3."""
    s = _match_to_set_prob(p_match, best_of)
    q = 1 - s
    if best_of == 3:
        return {
            "p1 2-0": s * s,      "p1 2-1": 2 * s * s * q,
            "p2 2-0": q * q,      "p2 2-1": 2 * q * q * s,
            "two_sets": s * s + q * q, "three_sets": 2 * s * q,
        }
    return {
        "p1 3-0": s ** 3,             "p1 3-1": 3 * s ** 3 * q,   "p1 3-2": 6 * s ** 3 * q * q,
        "p2 3-0": q ** 3,             "p2 3-1": 3 * q ** 3 * s,   "p2 3-2": 6 * q ** 3 * s * s,
    }


def analyse_tennis_sets_match(match_id: str, p1: str, p2: str,
                              p1_match_prob: float, conn) -> list[dict]:
    """Value bets on Betfair SET_BETTING using a set-independence model fed by the
    calibrated match-win probability. Reuses the match model — no new training."""
    odds_df = get_all_odds_for_match(match_id, conn)
    if odds_df.empty:
        return []
    sb = odds_df[odds_df["market"] == "set_betting"]
    if sb.empty:
        return []

    scores = set()
    for sel in sb["selection"]:
        parts = sel.rsplit(" ", 1)
        if len(parts) == 2 and "-" in parts[1]:
            scores.add(parts[1])
    best_of = 5 if scores & {"3-0", "3-1", "3-2"} else 3
    dist = _set_distribution(p1_match_prob, best_of)

    grouped = sb.groupby("selection")["odds"].max()
    # best-of-3 has 4 runners, best-of-5 has 6; require a full book to vig-remove
    if len(grouped) < (6 if best_of == 5 else 4):
        return []
    mkt = dict(zip(grouped.index, vig_removed_probs(grouped.values.tolist())))

    p1_l, p2_l = p1.lower(), p2.lower()
    opps = []
    for sel, sel_odds in grouped.items():
        parts = sel.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        player, score = parts
        pl = player.lower()
        if p1_l in pl or pl in p1_l:
            key = f"p1 {score}"
        elif p2_l in pl or pl in p2_l:
            key = f"p2 {score}"
        else:
            continue
        model_p = dist.get(key)
        if model_p is None:
            continue

        best_odds = float(sel_odds)
        if not (MIN_ODDS_TENNIS <= best_odds <= MAX_ODDS):
            continue
        edge = compute_edge(model_p, mkt[sel])
        if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
            continue
        stake = kelly_stake(model_p, best_odds)
        if stake < MIN_STAKE_PCT:
            continue

        opps.append({
            "match_id": match_id,
            "sport": "tennis",
            "selection": sel,
            "predicted_prob": round(model_p, 6),
            "implied_prob": round(mkt[sel], 6),
            "value_edge": round(edge, 6),
            "best_odds": round(best_odds, 4),
            "bookmaker": "betfair_ex",
            "kelly_fraction": round(stake / KELLY_FRACTION, 6),
            "recommended_stake_pct": round(stake, 6),
            "confidence": confidence_label(edge, stake),
            "market_status": "paper_only",  # derivative — validate via CLV before approving
            "market": "set_betting",
        })
    return opps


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

        model_p = _market_anchor(model_p, sharp_ref)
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
        model_p = _market_anchor(model_p, sharp_ref)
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
        model_p = _market_anchor(model_p, sharp_ref)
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
        model_p = _market_anchor(model_p, sharp_ref)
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
        model_p = _market_anchor(model_p, sharp_ref)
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

def _detect_asian_handicap_value(match_id: str, conn) -> list:
    """Value bets from Betfair Asian Handicap markets using vig-removed probabilities."""
    cur = conn.cursor()
    bets = []
    try:
        cur.execute("""
            SELECT selection, odds FROM odds
            WHERE match_id = %s AND market = 'asian_handicap' AND bookmaker = 'betfair_ex'
            ORDER BY recorded_at DESC LIMIT 10
        """, (match_id,))
        rows = cur.fetchall()
        prices = {row[0]: float(row[1]) for row in rows if row[1] and float(row[1]) > 1.01}
        if len(prices) < 2:
            return []
        raw   = {sel: 1.0 / p for sel, p in prices.items()}
        total = sum(raw.values())
        fair  = {sel: p / total for sel, p in raw.items()}
        for sel, fp in fair.items():
            price = prices.get(sel)
            if not price:
                continue
            edge = fp - (1.0 / price)
            if edge >= MIN_VALUE_EDGE and fp >= MIN_PROB["asian_handicap"]:
                bets.append({
                    "match_id": match_id, "sport": "asian_handicap",
                    "market": "asian_handicap", "selection": sel,
                    "predicted_prob": fp, "implied_prob": 1.0 / price,
                    "value_edge": edge, "best_odds": price, "bookmaker": "betfair_ex",
                    "kelly_fraction": edge / (price - 1),
                    "recommended_stake_pct": min(0.03, 0.25 * edge / (price - 1)),
                    "confidence": "MEDIUM" if edge >= 0.06 else "LOW",
                    "market_status": "paper_only",
                })
    finally:
        cur.close()
    return bets


def _analyse_simple_h2h(match_id: str, sport: str, conn) -> list:
    """
    Generic h2h value analyser for sports without trained ML models (MMA, Darts).
    Uses vig-removed Betfair odds to estimate fair probability and finds edge.
    """
    cur  = conn.cursor()
    bets = []
    try:
        cur.execute("""
            SELECT selection, odds FROM odds
            WHERE match_id = %s AND market = 'h2h' AND bookmaker = 'betfair_ex'
            ORDER BY recorded_at DESC LIMIT 6
        """, (match_id,))
        rows = cur.fetchall()
        prices = {sel: float(price) for sel, price in rows if price and float(price) > 1.01}
        if len(prices) < 2:
            return []
        raw   = {sel: 1.0 / p for sel, p in prices.items()}
        total = sum(raw.values())
        fair  = {sel: p / total for sel, p in raw.items()}
        min_p = MIN_PROB.get(sport, 0.60)
        for sel, fp in fair.items():
            price = prices.get(sel)
            if not price:
                continue
            edge = fp - (1.0 / price)
            if edge >= MIN_VALUE_EDGE and fp >= min_p:
                bets.append({
                    "match_id": match_id, "sport": sport,
                    "market": "h2h", "selection": sel,
                    "predicted_prob": fp, "implied_prob": 1.0 / price,
                    "value_edge": edge, "best_odds": price, "bookmaker": "betfair_ex",
                    "kelly_fraction": edge / (price - 1),
                    "recommended_stake_pct": min(0.03, 0.25 * edge / (price - 1)),
                    "confidence": "MEDIUM" if edge >= 0.06 else "LOW",
                    "market_status": "paper_only",
                })
    finally:
        cur.close()
    return bets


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

    # Latest AUC per model — gates low-skill markets/leagues out of betting.
    cur.execute("""
        SELECT sport, roc_auc FROM model_runs mr
        WHERE ran_at = (SELECT MAX(ran_at) FROM model_runs WHERE sport = mr.sport)
    """)
    _auc_map = {r[0]: float(r[1] or 0) for r in cur.fetchall()}

    # ── Soccer Predictions ──
    if "soccer" in DISABLED_MARKETS:
        log.info("Soccer disabled — skipping")
    elif soccer_model or league_models:
        cur.execute("""
            SELECT match_id, home_team, away_team, league, match_date
            FROM matches
            WHERE sport = 'soccer' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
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

                # Bet-eligibility: skip leagues whose model lacks skill (AUC < MIN_BET_AUC)
                _model_auc = _auc_map.get(league, _auc_map.get('soccer', 1.0))
                if _model_auc < MIN_BET_AUC:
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

                # O/U scoring — disabled (AUC 0.583, no edge)
                if soccer_ou_model and "soccer_ou" not in DISABLED_MARKETS:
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
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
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

        # Coverage guard: the model can only rate players it has seen during
        # training. ITF/Challenger/qualifier players absent from the ATP/WTA
        # history produce a meaningless ~0.50 output, so skip any match where
        # either player has fewer than MIN_TENNIS_HISTORY past matches.
        MIN_TENNIS_HISTORY = 3
        _tennis_hist_counts = pd.concat(
            [hist_df["player1"], hist_df["player2"]]
        ).value_counts()
        _skipped_no_hist = 0

        for row in upcoming_tennis:
            match_id, p1, p2, league, match_date = row
            if (_tennis_hist_counts.get(p1, 0) < MIN_TENNIS_HISTORY or
                    _tennis_hist_counts.get(p2, 0) < MIN_TENNIS_HISTORY):
                _skipped_no_hist += 1
                continue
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
                # Temperature scaling (TENNIS_TEMP, kept in sync with the backtest).
                # The model output is already calibrated; TENNIS_TEMP>1 only softens
                # it further. TENNIS_TEMP=1.0 uses the calibrated probability as-is.
                _raw = float(np.clip(proba[0][1], 1e-7, 1 - 1e-7))
                if TENNIS_TEMP != 1.0:
                    _logit = np.log(_raw / (1 - _raw))
                    p1_prob = float(1.0 / (1.0 + np.exp(-_logit / TENNIS_TEMP)))
                else:
                    p1_prob = _raw
                opps = analyse_tennis_match(match_id, p1, p2, p1_prob, conn)
                all_opps.extend(opps)
                # Derivative: set-betting value from the same match probability
                if "set_betting" not in DISABLED_MARKETS:
                    all_opps.extend(analyse_tennis_sets_match(match_id, p1, p2, p1_prob, conn))
            except Exception as e:
                log.error(f"Tennis prediction error for {match_id}: {e}")

    # ── CS2 Predictions ──
    if cs2_model and "cs2" not in DISABLED_MARKETS:
        cur.execute("""
            SELECT match_id, player1, player2, league, match_date
            FROM matches
            WHERE sport = 'cs2' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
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
            SELECT match_id,
                   COALESCE(NULLIF(home_team,''), player1) as home_team,
                   COALESCE(NULLIF(away_team,''), player2) as away_team,
                   league, match_date
            FROM matches
            WHERE sport = 'cricket' AND status = 'upcoming'
              AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
        """)
        upcoming_cricket = cur.fetchall()
        log.info(f"Scoring {len(upcoming_cricket)} upcoming cricket matches")

        cur.execute("""
            SELECT match_id,
                   COALESCE(NULLIF(home_team,''), player1) as home_team,
                   COALESCE(NULLIF(away_team,''), player2) as away_team,
                   league, match_date,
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
              AND m.match_date > NOW() AND m.match_date < NOW() + INTERVAL '5 days'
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

    # ── MMA ─────────────────────────────────────────────────────────────────────
    if "mma" not in DISABLED_MARKETS:
        cur.execute("""
            SELECT DISTINCT match_id FROM odds
            WHERE match_id IN (
                SELECT match_id FROM matches
                WHERE sport = 'mma' AND status = 'upcoming'
                  AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
            ) AND bookmaker = 'betfair_ex' AND market = 'h2h'
            AND recorded_at > NOW() - INTERVAL '4 hours'
        """)
        for (mma_mid,) in cur.fetchall():
            all_opps.extend(_analyse_simple_h2h(mma_mid, "mma", conn))

    # ── Darts ────────────────────────────────────────────────────────────────────
    if "darts" not in DISABLED_MARKETS:
        cur.execute("""
            SELECT DISTINCT match_id FROM odds
            WHERE match_id IN (
                SELECT match_id FROM matches
                WHERE sport = 'darts' AND status = 'upcoming'
                  AND match_date > NOW() AND match_date < NOW() + INTERVAL '7 days'
            ) AND bookmaker = 'betfair_ex' AND market = 'h2h'
            AND recorded_at > NOW() - INTERVAL '4 hours'
        """)
        for (d_mid,) in cur.fetchall():
            all_opps.extend(_analyse_simple_h2h(d_mid, "darts", conn))

    # ── Asian Handicap ────────────────────────────────────────────────────────────
    if "asian_handicap" not in DISABLED_MARKETS:
        cur.execute("""
            SELECT DISTINCT match_id FROM odds
            WHERE market = 'asian_handicap' AND bookmaker = 'betfair_ex'
            AND recorded_at > NOW() - INTERVAL '4 hours'
        """)
        for (ah_mid,) in cur.fetchall():
            all_opps.extend(_detect_asian_handicap_value(ah_mid, conn))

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
                    kelly_fraction, recommended_stake_pct, confidence, market_status, market)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (match_id, selection, market)
                DO UPDATE SET
                    best_odds            = EXCLUDED.best_odds,
                    value_edge           = EXCLUDED.value_edge,
                    predicted_prob       = EXCLUDED.predicted_prob,
                    implied_prob         = EXCLUDED.implied_prob,
                    kelly_fraction       = EXCLUDED.kelly_fraction,
                    recommended_stake_pct = EXCLUDED.recommended_stake_pct,
                    confidence           = EXCLUDED.confidence,
                    model_version        = EXCLUDED.model_version
            """, (
                opp["match_id"], opp["sport"],
                model_version_map.get(opp["sport"],
                    soccer_model.version if soccer_model else "unknown"),
                opp["selection"], opp["predicted_prob"], opp["implied_prob"],
                opp["value_edge"], opp["best_odds"], opp["bookmaker"],
                opp["kelly_fraction"], opp["recommended_stake_pct"], opp["confidence"],
                opp.get("market_status", "paper_only"),
                opp.get("market", "h2h"),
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
