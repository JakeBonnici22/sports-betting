"""
Live trader: places real-money back bets on Betfair Exchange.

Runs alongside paper_trader.py — every prediction that meets the approval
criteria also gets a real bet placed if LIVE_TRADING_ENABLED=true.

Only APPROVED markets (tennis, p=0.023) are eligible for live bets.
Soccer/CS2 remain paper-only until they reach statistical significance.

Commission note: Betfair charges ~5% on net winnings. All edge calculations
here are adjusted for commission before placing.
"""

import os
import logging
from datetime import datetime, timezone
from typing import Optional

import psycopg2

log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

LIVE_ENABLED         = os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true"
LIVE_BANKROLL_GBP    = float(os.getenv("LIVE_BANKROLL_GBP", "200"))
LIVE_MAX_STAKE_GBP   = float(os.getenv("LIVE_MAX_STAKE_GBP", "5"))
LIVE_MIN_STAKE_GBP   = 2.00          # Betfair minimum
LIVE_KELLY_FRACTION  = 0.25
LIVE_MIN_ODDS        = 1.30
LIVE_MAX_ODDS        = 6.00
LIVE_ODDS_SLIP_PCT   = 0.03          # reject if odds dropped >3% from prediction
BETFAIR_COMMISSION   = 0.05          # 5% standard commission on net winnings
LIVE_MIN_EDGE        = 0.03          # minimum edge after commission

APPROVED_MARKETS = {"tennis"}        # only statistically significant markets trade live

DATABASE_URL = os.getenv("DATABASE_URL", "")


# ── DB helpers ────────────────────────────────────────────────────────────────

def _get_conn():
    return psycopg2.connect(DATABASE_URL)


def _get_live_bankroll(conn) -> float:
    """Compute current live bankroll: starting + sum of settled P&L."""
    cur = conn.cursor()
    cur.execute("SELECT COALESCE(SUM(pnl_gbp), 0) FROM live_bets WHERE status IN ('won','lost')")
    settled_pnl = float(cur.fetchone()[0])
    return LIVE_BANKROLL_GBP + settled_pnl


def _already_live_bet(match_id: str, selection: str, conn) -> bool:
    """True if a live bet already exists for this match+selection."""
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM live_bets WHERE match_id=%s AND selection=%s "
        "AND status NOT IN ('cancelled','lapsed')",
        (match_id, selection),
    )
    return cur.fetchone() is not None


def _count_open_live_bets(conn) -> int:
    cur = conn.cursor()
    cur.execute("SELECT count(*) FROM live_bets WHERE status='pending'")
    return int(cur.fetchone()[0])


# ── Commission-adjusted edge ───────────────────────────────────────────────────

def _effective_odds(back_odds: float, commission: float = BETFAIR_COMMISSION) -> float:
    """Effective payout after commission: stake × (odds-1) × (1-commission) + stake."""
    return 1.0 + (back_odds - 1.0) * (1.0 - commission)


def _commission_adj_edge(model_prob: float, back_odds: float) -> float:
    """
    True edge after Betfair commission.
    Compares model probability to the break-even probability at effective odds.
    """
    eff = _effective_odds(back_odds)
    if eff <= 1.0:
        return -1.0
    breakeven_prob = 1.0 / eff
    return model_prob - breakeven_prob


# ── Kelly stake ───────────────────────────────────────────────────────────────

def _kelly_stake_gbp(model_prob: float, back_odds: float, bankroll: float) -> float:
    """
    Fractional Kelly stake in GBP, adjusted for commission.
    f* = (b*p - q) / b   where b = effective_odds - 1
    """
    b = _effective_odds(back_odds) - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - model_prob
    f_star = (b * model_prob - q) / b
    if f_star <= 0:
        return 0.0
    stake = LIVE_KELLY_FRACTION * f_star * bankroll
    return min(max(stake, 0.0), LIVE_MAX_STAKE_GBP)


# ── Placement ─────────────────────────────────────────────────────────────────

def place_live_bet(prediction: dict) -> Optional[dict]:
    """
    Place a real-money back bet on Betfair for an approved tennis prediction.

    Pre-flight checks:
      1. LIVE_TRADING_ENABLED must be true
      2. Sport must be in APPROVED_MARKETS
      3. No duplicate live bet for same match+selection
      4. Commission-adjusted edge must exceed LIVE_MIN_EDGE
      5. Exchange odds must be within LIVE_ODDS_SLIP_PCT of prediction
      6. Stake must be ≥ £2 (Betfair minimum) and ≤ LIVE_MAX_STAKE_GBP
    """
    if not LIVE_ENABLED:
        return None

    sport = prediction.get("sport", "")
    if sport not in APPROVED_MARKETS:
        return None

    match_id  = prediction["match_id"]
    selection = prediction["selection"]
    pred_odds = float(prediction.get("best_odds", 0))
    model_p   = float(prediction.get("predicted_prob", 0))

    if pred_odds < LIVE_MIN_ODDS or pred_odds > LIVE_MAX_ODDS:
        log.debug(f"Live: odds {pred_odds} out of range for {selection}")
        return None

    conn = _get_conn()
    try:
        if _already_live_bet(match_id, selection, conn):
            log.debug(f"Live: already bet on {selection} in {match_id}")
            return None

        if _count_open_live_bets(conn) >= 10:
            log.warning("Live: max open live bets reached (10)")
            return None

        # Determine player identities for market lookup
        p1 = prediction.get("player1") or prediction.get("home_team") or ""
        p2 = prediction.get("player2") or prediction.get("away_team") or ""

        # Import here to avoid startup errors when LIVE_ENABLED=false
        from src.execution.betfair_client import get_client
        bf = get_client()

        market_id, p1_sel_id, p2_sel_id = bf.find_tennis_market(p1, p2)
        if market_id is None:
            log.warning(f"Live: could not find Betfair market for {p1} vs {p2}")
            return None

        # Determine which selection ID maps to our pick
        # Our selection is the player name — match to p1 or p2
        from difflib import SequenceMatcher
        sim_p1 = SequenceMatcher(None, selection.lower(), p1.lower()).ratio()
        sim_p2 = SequenceMatcher(None, selection.lower(), p2.lower()).ratio()
        selection_id = p1_sel_id if sim_p1 >= sim_p2 else p2_sel_id

        # Get live exchange odds
        live_odds = bf.get_best_back_odds(market_id, selection_id)
        if live_odds is None:
            log.warning(f"Live: no back liquidity for {selection}")
            return None

        # Slippage check: reject if odds dropped too much from our prediction
        slip = (pred_odds - live_odds) / pred_odds
        if slip > LIVE_ODDS_SLIP_PCT:
            log.warning(
                f"Live: odds slipped {slip:.1%} ({pred_odds:.2f}→{live_odds:.2f}) "
                f"for {selection} — skipping"
            )
            return None

        # Commission-adjusted edge check
        adj_edge = _commission_adj_edge(model_p, live_odds)
        if adj_edge < LIVE_MIN_EDGE:
            log.info(
                f"Live: commission-adj edge {adj_edge:.1%} < {LIVE_MIN_EDGE:.1%} "
                f"for {selection} — not worth it after Betfair 5% cut"
            )
            return None

        # Kelly stake
        bankroll = _get_live_bankroll(conn)
        stake_gbp = _kelly_stake_gbp(model_p, live_odds, bankroll)

        if stake_gbp < LIVE_MIN_STAKE_GBP:
            log.info(f"Live: stake £{stake_gbp:.2f} below Betfair minimum £{LIVE_MIN_STAKE_GBP}")
            return None

        # Place the bet
        min_acceptable_odds = round(live_odds * (1 - LIVE_ODDS_SLIP_PCT), 2)
        order = bf.place_back_bet(market_id, selection_id, stake_gbp, min_acceptable_odds)
        if order is None:
            return None

        # Persist to live_bets
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO live_bets (
                prediction_id, match_id, sport, selection,
                betfair_market_id, betfair_selection_id, betfair_bet_id,
                requested_stake_gbp, matched_stake_gbp,
                requested_odds, matched_odds,
                commission_pct, status
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
            RETURNING id
        """, (
            prediction.get("id"),
            match_id, sport, selection,
            order["market_id"], order["selection_id"], order["bet_id"],
            order["requested_stake_gbp"], order["matched_stake_gbp"],
            order["requested_odds"], order["matched_odds"],
            BETFAIR_COMMISSION,
        ))
        live_bet_id = cur.fetchone()[0]
        conn.commit()

        log.info(
            f"Live bet placed: id={live_bet_id} bet_id={order['bet_id']} "
            f"{selection} @{order['matched_odds']:.2f} "
            f"stake=£{order['matched_stake_gbp']:.2f} "
            f"commission-adj-edge={adj_edge:.1%}"
        )

        from src.execution.alerts import alert_bet_placed
        alert_bet_placed(
            selection=selection,
            odds=order["matched_odds"],
            stake_gbp=order["matched_stake_gbp"],
            adj_edge=adj_edge,
            bet_id=order["bet_id"],
        )

        return {**order, "live_bet_id": live_bet_id}

    except Exception as e:
        log.error(f"Live bet error for {selection}: {e}", exc_info=True)
        conn.rollback()
        return None
    finally:
        conn.close()


# ── Settlement ────────────────────────────────────────────────────────────────

def settle_live_bets() -> dict:
    """
    Settle pending live bets for completed matches.

    1. Find pending live_bets where match status='finished'
    2. Determine win/loss from match result
    3. Calculate P&L net of commission
    4. Update live_bets record
    """
    conn = _get_conn()
    settled = won = lost = 0
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT lb.id, lb.match_id, lb.selection,
                   lb.matched_stake_gbp, lb.matched_odds, lb.commission_pct,
                   lb.betfair_bet_id, lb.betfair_market_id, lb.betfair_selection_id,
                   m.winner, m.status
            FROM live_bets lb
            JOIN matches m ON lb.match_id = m.match_id
            WHERE lb.status = 'pending'
              AND m.status = 'finished'
        """)
        pending = cur.fetchall()

        from difflib import SequenceMatcher
        from src.execution.betfair_client import get_client
        bf = get_client()

        for row in pending:
            (lb_id, match_id, selection, stake, odds, commission,
             bet_id, market_id, sel_id, winner, match_status) = row

            if not winner:
                continue

            # Determine result: does our selection match the winner?
            sim = SequenceMatcher(None, selection.lower(), winner.lower()).ratio()
            won_bet = sim >= 0.70

            if won_bet:
                # Net P&L = stake × (odds-1) × (1-commission)
                gross_profit = float(stake) * (float(odds) - 1.0)
                pnl_gbp = round(gross_profit * (1.0 - float(commission)), 2)
                status = "won"
                won += 1
            else:
                pnl_gbp = round(-float(stake), 2)
                status = "lost"
                lost += 1

            # Fetch closing odds for CLV calculation
            closing_odds = None
            clv = None
            try:
                closing_odds = bf.get_best_back_odds(market_id, sel_id)
                if closing_odds and closing_odds > 1.0:
                    clv = round((float(odds) - closing_odds) / closing_odds, 6)
            except Exception as clv_err:
                log.debug(f"Live: CLV fetch failed for {bet_id}: {clv_err}")

            cur.execute("""
                UPDATE live_bets
                SET status=%s, pnl_gbp=%s, settled_at=NOW(),
                    closing_odds=%s, clv=%s
                WHERE id=%s
            """, (status, pnl_gbp, closing_odds, clv, lb_id))
            settled += 1
            clv_str = f" CLV={clv:+.1%}" if clv is not None else ""
            log.info(
                f"Live settled: id={lb_id} bet_id={bet_id} "
                f"{selection} → {status} P&L=£{pnl_gbp:+.2f}{clv_str}"
            )

            from src.execution.alerts import alert_bet_settled
            alert_bet_settled(
                selection=selection,
                status=status,
                pnl_gbp=pnl_gbp,
                clv=clv,
                bet_id=bet_id,
            )

        conn.commit()
    except Exception as e:
        log.error(f"Live settlement error: {e}", exc_info=True)
        conn.rollback()
    finally:
        conn.close()

    log.info(f"Live settlement: {settled} bets settled ({won} won, {lost} lost)")
    return {"settled": settled, "won": won, "lost": lost}


# ── Entry points (called by scheduler) ───────────────────────────────────────

def run_live_auto_place(predictions: list[dict]):
    """
    Place live bets for all approved predictions.
    Called by scheduler after paper_trader.run_auto_place().
    """
    if not LIVE_ENABLED:
        log.info("Live trading disabled (LIVE_TRADING_ENABLED=false)")
        return

    placed = 0
    for pred in predictions:
        if pred.get("market_status") == "approved":
            result = place_live_bet(pred)
            if result:
                placed += 1

    log.info(f"Live placement complete: {placed} bets placed")


def run_live_auto_settle():
    """Auto-settle live bets. Called by scheduler hourly."""
    if not LIVE_ENABLED:
        return
    settle_live_bets()
