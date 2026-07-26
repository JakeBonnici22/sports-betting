"""
Paper Trading Engine
====================
Automatically places virtual bets based on model predictions.
Uses real market odds from The Odds API to simulate realistic execution.

Features:
- Configurable starting bankroll (default: 1000 units)
- Auto-places bets when value edge meets threshold
- Tracks open positions with current market odds
- Auto-settles when match results come in
- Simulates realistic execution: checks odds haven't moved >5% before placing
- Enforces per-bet stake limits and max daily exposure
- Full audit trail of every action
"""

import os
import logging
import json
from datetime import datetime, timedelta
from typing import Optional
import psycopg2
import psycopg2.extras

log = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")

# ── Bankroll & Risk Config ─────────────────────────────────────────────────────

STARTING_BANKROLL = float(os.getenv("PAPER_BANKROLL", "1000.0"))
MAX_DAILY_EXPOSURE = 0.10        # Max 10% of bankroll at risk per day
MAX_OPEN_BETS = 20               # Never hold more than 20 open positions
MAX_SINGLE_STAKE_PCT = 0.03      # Hard cap: 3% per bet
MIN_SINGLE_STAKE_PCT = 0.005     # Floor: 0.5% per bet (not worth it below)
KELLY_FRACTION = 0.25            # Fractional Kelly used in value_engine predictions
ODDS_SLIP_TOLERANCE = 0.05       # Reject bet if odds moved >5% since prediction
MIN_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}  # Paper-track all positive-edge bets (Kelly sizes by edge); CLV validates them
AVOID_DUPLICATE_MATCH = True     # Never bet both sides of same match


def get_db():
    conn = psycopg2.connect(DB_URL)
    conn.cursor_factory = psycopg2.extras.RealDictCursor
    return conn


# ── Bankroll State ─────────────────────────────────────────────────────────────

def get_bankroll_state(conn) -> dict:
    """
    Get current bankroll: starting + all settled P&L.
    Returns dict with current_balance, open_exposure, available_balance.
    """
    cur = conn.cursor()

    # Total settled P&L
    cur.execute("""
        SELECT COALESCE(SUM(pnl), 0) as settled_pnl
        FROM bets WHERE status IN ('won', 'lost')
    """)
    settled_pnl = float(cur.fetchone()["settled_pnl"])

    # Current open exposure (stakes at risk)
    cur.execute("""
        SELECT COALESCE(SUM(stake_units), 0) as open_exposure
        FROM bets WHERE status = 'pending'
    """)
    open_exposure = float(cur.fetchone()["open_exposure"])

    # Today's exposure already placed
    cur.execute("""
        SELECT COALESCE(SUM(stake_units), 0) as today_exposure
        FROM bets
        WHERE status IN ('pending', 'won', 'lost')
          AND DATE(created_at) = CURRENT_DATE
    """)
    today_exposure = float(cur.fetchone()["today_exposure"])

    # Open bet count
    cur.execute("SELECT COUNT(*) as cnt FROM bets WHERE status = 'pending'")
    open_count = int(cur.fetchone()["cnt"])

    cur.close()

    current_balance = STARTING_BANKROLL + settled_pnl
    available_balance = current_balance - open_exposure

    return {
        "starting_bankroll": STARTING_BANKROLL,
        "settled_pnl": round(settled_pnl, 4),
        "current_balance": round(current_balance, 4),
        "open_exposure": round(open_exposure, 4),
        "available_balance": round(available_balance, 4),
        "today_exposure": round(today_exposure, 4),
        "open_bet_count": open_count,
        "roi_pct": round((settled_pnl / STARTING_BANKROLL) * 100, 3),
    }


# ── Odds Freshness Check ───────────────────────────────────────────────────────

def get_current_best_odds(match_id: str, selection: str, conn) -> tuple[float, str]:
    """
    Re-fetch the current best odds for a selection from DB.
    Uses the latest odds snapshot for the match (within 12h), aligned with the fetch cadence.
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT bookmaker, odds
        FROM odds
        WHERE match_id = %s
          AND selection ILIKE %s
          AND recorded_at = (
              SELECT MAX(recorded_at) FROM odds
              WHERE match_id = %s AND recorded_at > NOW() - INTERVAL '12 hours'
          )
        ORDER BY odds DESC
        LIMIT 1
    """, (match_id, f"%{selection[:8]}%", match_id))
    row = cur.fetchone()
    cur.close()
    if row:
        return float(row["odds"]), row["bookmaker"]
    return 0.0, ""


def odds_still_valid(predicted_odds: float, current_odds: float) -> bool:
    """
    Check odds haven't moved adversely by more than ODDS_SLIP_TOLERANCE.
    We only reject if odds DROPPED (got worse). If they improved, we take it.
    """
    if current_odds <= 0:
        return False
    # Odds dropped by more than tolerance → reject
    slip = (predicted_odds - current_odds) / predicted_odds
    return slip <= ODDS_SLIP_TOLERANCE



def _migrate_clv_columns(conn):
    """Idempotent migration: add closing_odds and clv_pct to bets table."""
    cur = conn.cursor()
    cur.execute("ALTER TABLE bets ADD COLUMN IF NOT EXISTS closing_odds NUMERIC(10,4)")
    cur.execute("ALTER TABLE bets ADD COLUMN IF NOT EXISTS clv_pct NUMERIC(8,4)")
    conn.commit()
    cur.close()


def _get_closing_odds(match_id: str, selection: str, match_date, conn) -> Optional[float]:
    """
    Return the last recorded odds for this selection before match start.
    Prefers Pinnacle (sharpest book) then Betfair/Matchbook, then any book.
    This is the most meaningful CLV benchmark.
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT odds
        FROM odds
        WHERE match_id = %s
          AND selection ILIKE %s
          AND recorded_at <= %s
        ORDER BY
          CASE bookmaker
            WHEN 'pinnacle'       THEN 0
            WHEN 'betfair_ex_eu'  THEN 1
            WHEN 'matchbook'      THEN 1
            ELSE 2
          END,
          recorded_at DESC
        LIMIT 1
    """, (match_id, f"%{selection[:10]}%", match_date))
    row = cur.fetchone()
    cur.close()
    return float(row["odds"]) if row else None


# ── Duplicate Check ────────────────────────────────────────────────────────────

def already_bet_on_market(match_id: str, market: str, selection: str, conn) -> bool:
    """Check if we already have an open bet on this match+market+selection combo.
    Allows betting multiple markets on the same match (e.g. H2H + O/U)."""
    cur = conn.cursor()
    cur.execute("""
        SELECT COUNT(*) as cnt FROM bets
        WHERE match_id = %s AND market = %s AND selection = %s AND status = 'pending'
    """, (match_id, market, selection))
    cnt = int(cur.fetchone()["cnt"])
    cur.close()
    return cnt > 0


def already_placed_prediction(prediction_id: int, conn) -> bool:
    """Check if this specific prediction already has a bet."""
    cur = conn.cursor()
    cur.execute("""
        SELECT COUNT(*) as cnt FROM bets WHERE prediction_id = %s
    """, (prediction_id,))
    cnt = int(cur.fetchone()["cnt"])
    cur.close()
    return cnt > 0


# ── Bet Placement ──────────────────────────────────────────────────────────────

def _drawdown_kelly_multiplier(sport: str, conn) -> float:
    """
    Drawdown circuit breaker: if the last 10 settled bets for this sport
    are net-negative by >2 units, drop Kelly to 0.1x to preserve bankroll.
    Resets automatically once the trailing window turns positive.
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT COALESCE(SUM(pnl), 0) as recent_pnl
        FROM (
            SELECT pnl FROM bets
            WHERE status = 'settled' AND sport = %s
            ORDER BY created_at DESC LIMIT 10
        ) recent
    """, (sport,))
    recent_pnl = float(cur.fetchone()["recent_pnl"])
    cur.close()
    if recent_pnl < -2.0:
        log.warning(f"[{sport}] Drawdown protection: last-10 P&L={recent_pnl:.2f}u → Kelly 0.1x")
        return 0.1
    return 1.0


def calculate_stake(bankroll: dict, recommended_stake_pct: float) -> float:
    """
    Calculate actual stake in units.
    Uses recommended Kelly fraction but enforces all hard limits.
    """
    balance = bankroll["current_balance"]
    stake_pct = min(recommended_stake_pct, MAX_SINGLE_STAKE_PCT)
    stake_pct = max(stake_pct, MIN_SINGLE_STAKE_PCT)
    stake = balance * stake_pct
    return round(stake, 4)


def place_paper_bet(prediction: dict, conn) -> Optional[dict]:
    """
    Attempt to place a paper bet for a given prediction.
    Returns bet record if placed, None if rejected with reason logged.
    """
    pred_id = prediction["id"]
    match_id = prediction["match_id"]
    selection = prediction["selection"]
    confidence = prediction["confidence"]

    # ── Pre-flight checks ──────────────────────────────────────────
    if confidence not in MIN_CONFIDENCE:
        return None  # Silently skip LOW confidence

    if already_placed_prediction(pred_id, conn):
        return None  # Already bet this prediction

    market = prediction.get("market", "h2h")
    if AVOID_DUPLICATE_MATCH and already_bet_on_market(match_id, market, selection, conn):
        log.debug(f"Skipping {match_id}/{market}/{selection}: duplicate open bet")
        return None

    bankroll = get_bankroll_state(conn)

    if bankroll["open_bet_count"] >= MAX_OPEN_BETS:
        log.debug(f"Max open bets reached — skipping {selection}")
        return None

    max_daily = bankroll["current_balance"] * MAX_DAILY_EXPOSURE
    if bankroll["today_exposure"] >= max_daily:
        log.debug(f"Daily exposure limit reached — skipping {selection}")
        return None

    if bankroll["available_balance"] <= 0:
        log.debug(f"No available balance — skipping {selection}")
        return None

    # ── Odds freshness check ───────────────────────────────────────
    predicted_odds = float(prediction["best_odds"])
    current_odds, current_book = get_current_best_odds(match_id, selection, conn)

    if current_odds <= 0:
        log.info(f"No current odds found for {selection} on {match_id} — skipping")
        return None

    if not odds_still_valid(predicted_odds, current_odds):
        slip_pct = round((predicted_odds - current_odds) / predicted_odds * 100, 1)
        log.info(f"Odds slipped {slip_pct}% for {selection} ({predicted_odds} → {current_odds}) — skipping")
        return None

    # Use current (possibly better) odds
    execution_odds = current_odds
    bookmaker = current_book or prediction["bookmaker"]

    # ── Calculate stake (with drawdown circuit breaker) ────────────
    sport = prediction.get("sport", "")
    kelly_mult = _drawdown_kelly_multiplier(sport, conn)
    stake = calculate_stake(bankroll, float(prediction["recommended_stake_pct"]) * kelly_mult)

    # Clamp to available daily headroom
    daily_headroom = max_daily - bankroll["today_exposure"]
    stake = min(stake, daily_headroom, bankroll["available_balance"])

    if stake < (bankroll["current_balance"] * MIN_SINGLE_STAKE_PCT):
        log.debug(f"Stake {stake:.4f} below minimum — skipping {selection}")
        return None

    # ── Place the bet ──────────────────────────────────────────────
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO bets (prediction_id, match_id, sport, selection,
                          stake_units, odds, status, market, market_status, created_at)
        VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s, %s, NOW())
        RETURNING id
    """, (
        pred_id, match_id, prediction["sport"],
        selection, stake, execution_odds,
        prediction.get("market", "h2h"),
        prediction.get("market_status", "paper_only"),
    ))
    bet_id = cur.fetchone()["id"]

    # Log the action
    cur.execute("""
        INSERT INTO paper_trading_log
            (bet_id, action, details, bankroll_before, bankroll_after)
        VALUES (%s, 'PLACE', %s, %s, %s)
    """, (
        bet_id,
        json.dumps({
            "selection": selection,
            "odds": execution_odds,
            "bookmaker": bookmaker,
            "stake_pct": round(stake / bankroll["current_balance"] * 100, 3),
            "confidence": confidence,
            "edge": float(prediction["value_edge"]),
            "predicted_prob": float(prediction["predicted_prob"]),
        }),
        bankroll["current_balance"],
        bankroll["current_balance"],  # unchanged until settlement
    ))

    conn.commit()
    cur.close()

    log.info(
        f"✅ PLACED [{confidence}] {prediction['sport'].upper()} | "
        f"{selection} @ {execution_odds} | "
        f"Stake: {stake:.2f}u | Edge: {float(prediction['value_edge'])*100:.1f}% | "
        f"Book: {bookmaker}"
    )

    return {
        "bet_id": bet_id,
        "selection": selection,
        "odds": execution_odds,
        "stake": stake,
        "bookmaker": bookmaker,
        "confidence": confidence,
    }


# ── Auto-Settlement ────────────────────────────────────────────────────────────

def settle_pending_bets(conn) -> dict:
    """
    Auto-settle all pending bets where the match has finished.
    Determines result from match data and calculates P&L.
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT b.id, b.selection, b.odds, b.stake_units, b.match_id, b.sport,
               b.market,
               m.home_team, m.away_team, m.player1, m.player2,
               m.winner, m.home_score, m.away_score, m.status as match_status,
               m.match_date
        FROM bets b
        JOIN matches m ON b.match_id = m.match_id
        WHERE b.status = 'pending'
          AND m.status = 'finished'
    """)
    pending = cur.fetchall()

    stats = {"settled": 0, "won": 0, "lost": 0, "total_pnl": 0.0, "unresolved": 0}

    for bet in pending:
        result = determine_result(bet)
        if result is None:
            # Log unresolvable bet so it doesn't silently rot
            stats["unresolved"] += 1
            log.warning(
                f"UNRESOLVED bet #{bet['id']} | {bet['sport']} | "
                f"selection='{bet['selection']}' | match={bet['match_id']} | "
                f"home='{bet.get('home_team')}' away='{bet.get('away_team')}' "
                f"p1='{bet.get('player1')}' p2='{bet.get('player2')}' "
                f"winner='{bet.get('winner')}' score={bet.get('home_score')}-{bet.get('away_score')}"
            )
            cur.execute("""
                INSERT INTO paper_trading_log
                    (bet_id, action, details, bankroll_before, bankroll_after)
                VALUES (%s, 'FLAG_UNRESOLVED', %s, %s, %s)
            """, (
                bet["id"],
                json.dumps({
                    "reason": "Cannot match selection to match result",
                    "selection": bet["selection"],
                    "home": bet.get("home_team"),
                    "away": bet.get("away_team"),
                    "player1": bet.get("player1"),
                    "player2": bet.get("player2"),
                    "winner": bet.get("winner"),
                }),
                0.0, 0.0,
            ))
            conn.commit()
            continue

        pnl = (float(bet["stake_units"]) * (float(bet["odds"]) - 1)
               if result == "won"
               else -float(bet["stake_units"]))

        closing_odds = _get_closing_odds(bet["match_id"], bet["selection"], bet["match_date"], conn)
        clv_pct = None
        if closing_odds and closing_odds > 0:
            clv_pct = round((float(bet["odds"]) - closing_odds) / closing_odds * 100, 3)

        bankroll_before = get_bankroll_state(conn)["current_balance"]

        cur.execute("""
            UPDATE bets
            SET status = %s, pnl = %s, settled_at = NOW(),
                closing_odds = %s, clv_pct = %s
            WHERE id = %s
        """, (result, pnl, closing_odds, clv_pct, bet["id"]))

        bankroll_after = bankroll_before + pnl

        cur.execute("""
            INSERT INTO paper_trading_log
                (bet_id, action, details, bankroll_before, bankroll_after)
            VALUES (%s, %s, %s, %s, %s)
        """, (
            bet["id"],
            f"SETTLE_{result.upper()}",
            json.dumps({
                "pnl": round(pnl, 4),
                "odds": float(bet["odds"]),
                "stake": float(bet["stake_units"]),
                "selection": bet["selection"],
            }),
            round(bankroll_before, 4),
            round(bankroll_after, 4),
        ))

        conn.commit()

        emoji = "✅" if result == "won" else "❌"
        clv_str = f" | CLV: {clv_pct:+.1f}%" if clv_pct is not None else ""
        log.info(
            f"{emoji} SETTLED | {bet['sport'].upper()} | "
            f"{bet['selection']} @ {float(bet['odds']):.2f} | "
            f"P&L: {pnl:+.2f}u{clv_str}"
        )

        stats["settled"] += 1
        stats[result] += 1
        stats["total_pnl"] += pnl

    cur.close()
    return stats


def determine_result(bet: dict) -> Optional[str]:
    """Determine if a bet won or lost based on match result."""
    selection = (bet["selection"] or "").strip()
    sport = bet["sport"]
    market = (bet.get("market") or "h2h").strip()

    # ── Corners over/under ───────────────────────────────────────────────────
    if market == "corners_ou":
        home_score = bet.get("home_score")
        away_score = bet.get("away_score")
        if home_score is None or away_score is None:
            return None
        # Betfair corners lines vary; we store selection as "Over" / "Under"
        # Actual corner total not in DB yet — defer until corners_total column added
        return None  # TODO: add corners_total column to matches

    # ── Asian Handicap ────────────────────────────────────────────────────────
    if market == "asian_handicap":
        home_score = bet.get("home_score")
        away_score = bet.get("away_score")
        if home_score is None or away_score is None:
            return None
        home = (bet.get("home_team") or "").strip()
        away = (bet.get("away_team") or "").strip()
        # Parse handicap suffix: e.g. "Arsenal -0.5", "Chelsea +1"
        m = __import__("re").search(r'([+-]?\d+\.?\d*)\s*$', selection)
        if not m:
            return None
        handicap = float(m.group(1))
        # Quarter-ball (0.25 / 0.75) splits the stake — too complex for now
        if abs(handicap * 4) % 2 != 0:
            return None
        sel_l = selection.lower()
        if home.lower() in sel_l or sel_l in home.lower():
            adj = int(home_score) + handicap
        elif away.lower() in sel_l or sel_l in away.lower():
            adj = int(away_score) + handicap
            home_score, away_score = away_score, home_score  # flip for comparison
        else:
            return None
        if adj > int(away_score):
            return "won"
        elif adj < int(away_score):
            return "lost"
        return None  # push (whole-number handicap exact tie)

    # ── Over/Under 2.5 goals ──────────────────────────────────────────────────
    if market == "ou25":
        home_score = bet["home_score"]
        away_score = bet["away_score"]
        if home_score is None or away_score is None:
            return None
        total = int(home_score) + int(away_score)
        if selection == "Over":
            return "won" if total >= 3 else "lost"
        elif selection == "Under":
            return "won" if total < 3 else "lost"
        return None

    if sport in ("tennis", "cricket", "cs2_maps", "golf", "mma", "darts"):
        winner = (bet["winner"] or "").strip()
        if not winner:
            return None
        # Bidirectional match handles minor name format differences
        sel_l, win_l = selection.lower(), winner.lower()
        return "won" if (sel_l in win_l or win_l in sel_l) else "lost"

    else:  # soccer, cs2 (score-based h2h)
        home_score = bet["home_score"]
        away_score = bet["away_score"]
        home = (bet["home_team"] or "").strip()
        away = (bet["away_team"] or "").strip()

        if home_score is None or away_score is None:
            return None

        if selection == "Draw":
            return "won" if home_score == away_score else "lost"
        elif selection.lower() in home.lower() or home.lower() in selection.lower():
            return "won" if home_score > away_score else "lost"
        elif selection.lower() in away.lower() or away.lower() in selection.lower():
            return "won" if away_score > home_score else "lost"
        else:
            log.warning(f"Cannot match selection '{selection}' to {home} vs {away}")
            return None


# ── Daily Summary ──────────────────────────────────────────────────────────────

def log_daily_summary(conn):
    """Log and upsert daily performance summary."""
    cur = conn.cursor()
    today = datetime.now().date()

    cur.execute("""
        SELECT
            COUNT(*) as total_bets,
            SUM(CASE WHEN status = 'won' THEN 1 ELSE 0 END) as won,
            SUM(CASE WHEN status = 'lost' THEN 1 ELSE 0 END) as lost,
            SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) as pending,
            COALESCE(SUM(stake_units), 0) as staked,
            COALESCE(SUM(pnl), 0) as pnl
        FROM bets
        WHERE DATE(created_at) = %s
    """, (today,))
    row = dict(cur.fetchone())

    # Cumulative P&L
    cur.execute("SELECT COALESCE(SUM(pnl), 0) as cum FROM bets WHERE status IN ('won','lost')")
    cum_pnl = float(cur.fetchone()["cum"])

    roi = (float(row["pnl"]) / float(row["staked"]) * 100) if float(row["staked"]) > 0 else 0

    cur.execute("""
        INSERT INTO daily_performance
            (date, total_bets, won, lost, pending, total_staked, total_pnl, roi, cumulative_pnl)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (date) DO UPDATE SET
            total_bets = EXCLUDED.total_bets,
            won = EXCLUDED.won,
            lost = EXCLUDED.lost,
            pending = EXCLUDED.pending,
            total_staked = EXCLUDED.total_staked,
            total_pnl = EXCLUDED.total_pnl,
            roi = EXCLUDED.roi,
            cumulative_pnl = EXCLUDED.cumulative_pnl
    """, (
        today, row["total_bets"], row["won"], row["lost"], row["pending"],
        row["staked"], row["pnl"], roi, cum_pnl,
    ))
    conn.commit()
    cur.close()

    bankroll = get_bankroll_state(conn)
    log.info(
        f"📊 Daily Summary | "
        f"Bets: {row['total_bets']} | "
        f"W/L: {row['won']}/{row['lost']} | "
        f"P&L: {float(row['pnl']):+.2f}u | "
        f"Bankroll: {bankroll['current_balance']:.2f}u | "
        f"ROI: {bankroll['roi_pct']:+.2f}%"
    )


# ── Main Entry Points ──────────────────────────────────────────────────────────

def get_pending_predictions() -> list[dict]:
    """
    Return all fresh unacted predictions (last 12h, upcoming matches).
    Used by live_trader to share the same prediction set without re-querying.
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT p.*, m.player1, m.player2, m.home_team, m.away_team
            FROM predictions p
            LEFT JOIN bets b ON b.prediction_id = p.id
            JOIN matches m ON m.match_id = p.match_id
            WHERE b.id IS NULL
              AND p.confidence IN ('HIGH', 'MEDIUM', 'LOW')
              AND p.created_at > NOW() - INTERVAL '12 hours'
              AND m.status = 'upcoming'
              AND m.match_date > NOW() + INTERVAL '30 minutes'
              -- early lines (>24h out) only for approved markets: thin far
              -- markets on tracking sports inflate edges + hog the daily cap
              AND (p.market_status = 'approved'
                   OR m.match_date < NOW() + INTERVAL '24 hours')
            ORDER BY p.value_edge DESC
        """)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in rows]
    finally:
        conn.close()


def run_auto_place():
    """
    Main auto-placement loop.
    Fetches all unacted predictions and places paper bets for qualifying ones.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log.info("=== Auto Paper Trading: Placement Run ===")

    conn = get_db()
    bankroll = get_bankroll_state(conn)
    log.info(
        f"Bankroll: {bankroll['current_balance']:.2f}u | "
        f"Available: {bankroll['available_balance']:.2f}u | "
        f"Open bets: {bankroll['open_bet_count']}"
    )

    cur = conn.cursor()
    # Fetch all fresh predictions not yet acted on
    cur.execute("""
        SELECT p.*
        FROM predictions p
        LEFT JOIN bets b ON b.prediction_id = p.id
        WHERE b.id IS NULL
          AND p.confidence IN ('HIGH', 'MEDIUM', 'LOW')
          AND p.created_at > NOW() - INTERVAL '12 hours'
          AND EXISTS (
              SELECT 1 FROM matches m
              WHERE m.match_id = p.match_id
                AND m.status = 'upcoming'
                AND m.match_date > NOW() + INTERVAL '30 minutes'
                AND (p.market_status = 'approved'
                     OR m.match_date < NOW() + INTERVAL '24 hours')
          )
        ORDER BY p.value_edge DESC
    """)
    predictions = [dict(r) for r in cur.fetchall()]
    cur.close()

    # Place paper bets for ALL markets — market_status field distinguishes
    # approved (tennis) vs tracking (soccer, cs2) bets in dashboard
    approved = sum(1 for p in predictions if p.get("market_status") == "approved")
    tracking = len(predictions) - approved
    log.info(f"Evaluating {len(predictions)} unacted predictions "
             f"({approved} approved, {tracking} tracking)")

    placed = 0
    skipped = 0
    for pred in predictions:
        # Pre-check limits before each attempt to avoid repeated warning logs
        state = get_bankroll_state(conn)
        if state["open_bet_count"] >= MAX_OPEN_BETS:
            log.warning(f"Max open bets ({MAX_OPEN_BETS}) reached — stopping placement")
            break
        if state["today_exposure"] >= state["current_balance"] * MAX_DAILY_EXPOSURE:
            log.warning(
                f"Daily exposure limit reached "
                f"({state['today_exposure']:.2f}u / {state['current_balance'] * MAX_DAILY_EXPOSURE:.2f}u) "
                f"— stopping placement"
            )
            break
        if state["available_balance"] <= 0:
            log.warning("No available balance — stopping placement")
            break

        result = place_paper_bet(pred, conn)
        if result:
            placed += 1
        else:
            skipped += 1

    conn.close()
    log.info(f"=== Placement complete: {placed} placed, {skipped} skipped ===")
    return placed


def flag_stale_bets(conn):
    """
    Warn about pending bets on matches that should have finished >6 hours ago
    but are not yet marked as 'finished' in the matches table.
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT b.id, b.selection, b.sport, b.created_at, m.match_date, m.status as match_status
        FROM bets b
        JOIN matches m ON b.match_id = m.match_id
        WHERE b.status = 'pending'
          AND m.match_date < NOW() - INTERVAL '6 hours'
          AND m.status != 'finished'
    """)
    stale = cur.fetchall()
    cur.close()
    for bet in stale:
        log.warning(
            f"STALE bet #{bet['id']} | {bet['sport']} | '{bet['selection']}' | "
            f"match was {bet['match_date']} but match status is '{bet['match_status']}' — "
            f"match result may not have been ingested yet"
        )
    if stale:
        log.warning(f"{len(stale)} stale bets detected — check data ingestion pipeline")


def settle_derivative_bets(conn) -> dict:
    """Settle pending bets on Betfair derivative markets (set_betting,
    number_of_sets) against their OWN market result. The bet wins iff its stored
    Betfair selection_id matches the market's winning selection_id."""
    stats = {"settled": 0, "won": 0, "lost": 0, "void": 0, "total_pnl": 0.0}
    try:
        from src.execution.betfair_client import BetfairClient
        client = BetfairClient()
    except Exception as e:
        log.warning(f"Derivative settlement: Betfair login failed ({e})")
        return stats

    cur = conn.cursor()
    cur.execute("""
        SELECT b.id, b.match_id, b.selection, b.market, b.odds, b.stake_units,
               m.match_date, o.betfair_market_id, o.selection_id
        FROM bets b
        JOIN matches m ON b.match_id = m.match_id
        JOIN LATERAL (
            SELECT betfair_market_id, selection_id FROM odds
            WHERE match_id = b.match_id AND market = b.market AND selection = b.selection
              AND betfair_market_id IS NOT NULL AND selection_id IS NOT NULL
            LIMIT 1
        ) o ON TRUE
        WHERE b.status = 'pending'
          AND b.market IN ('set_betting', 'number_of_sets')
          AND m.match_date < NOW()
    """)
    rows = [dict(r) for r in cur.fetchall()]
    if not rows:
        cur.close()
        return stats

    market_ids = list({r["betfair_market_id"] for r in rows})
    outcomes = client.fetch_market_results(market_ids)  # {market_id: {sel_id: status}}

    for bet in rows:
        runner_status = outcomes.get(bet["betfair_market_id"])
        if not runner_status:
            continue  # market not settled yet — retry next cycle
        my_status = runner_status.get(bet["selection_id"], "")
        has_winner = any(st == "WINNER" for st in runner_status.values())
        if my_status == "REMOVED" or not has_winner:
            result = "void"; pnl = 0.0          # withdrawn / walkover — stake returned
        elif my_status == "WINNER":
            result = "won";  pnl = float(bet["stake_units"]) * (float(bet["odds"]) - 1)
        else:
            result = "lost"; pnl = -float(bet["stake_units"])

        # closing line: last price for THIS exact selection before the match started
        c2 = conn.cursor()
        c2.execute("""
            SELECT odds FROM odds
            WHERE match_id = %s AND selection = %s AND market = %s AND recorded_at < %s
            ORDER BY recorded_at DESC LIMIT 1
        """, (bet["match_id"], bet["selection"], bet["market"], bet["match_date"]))
        cr = c2.fetchone(); c2.close()
        closing = float(cr["odds"]) if cr else None
        clv = round((float(bet["odds"]) - closing) / closing * 100, 3) if closing and closing > 0 else None

        bb = get_bankroll_state(conn)["current_balance"]
        cur.execute("""
            UPDATE bets SET status=%s, pnl=%s, settled_at=NOW(), closing_odds=%s, clv_pct=%s
            WHERE id=%s
        """, (result, pnl, closing, clv, bet["id"]))
        cur.execute("""
            INSERT INTO paper_trading_log (bet_id, action, details, bankroll_before, bankroll_after)
            VALUES (%s, %s, %s, %s, %s)
        """, (bet["id"], f"SETTLE_{result.upper()}",
              json.dumps({"pnl": round(pnl, 4), "odds": float(bet["odds"]),
                          "stake": float(bet["stake_units"]),
                          "selection": bet["selection"], "market": bet["market"]}),
              round(bb, 4), round(bb + pnl, 4)))
        conn.commit()

        emoji = {"won": "✅", "lost": "❌", "void": "↩️"}.get(result, "❌")
        clv_str = f" | CLV: {clv:+.1f}%" if clv is not None else ""
        log.info(f"{emoji} SETTLED [deriv] | TENNIS {bet['market']} | "
                 f"{bet['selection']} @ {float(bet['odds']):.2f} | P&L: {pnl:+.2f}u{clv_str}")
        stats["settled"] += 1; stats[result] += 1; stats["total_pnl"] += pnl

    cur.close()
    return stats


def run_auto_settle():
    """Auto-settle all pending bets for finished matches."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log.info("=== Auto Paper Trading: Settlement Run ===")

    conn = get_db()
    _migrate_clv_columns(conn)
    flag_stale_bets(conn)
    stats = settle_pending_bets(conn)
    dstats = settle_derivative_bets(conn)
    for k in ("settled", "won", "lost", "total_pnl"):
        stats[k] += dstats.get(k, 0)

    if stats["settled"] > 0:
        log.info(
            f"Settled {stats['settled']} bets | "
            f"Won: {stats['won']} | Lost: {stats['lost']} | "
            f"P&L: {stats['total_pnl']:+.2f}u | "
            f"Unresolved: {stats['unresolved']}"
        )
        log_daily_summary(conn)
    else:
        log.info(f"No bets to settle (unresolved: {stats['unresolved']})")

    conn.close()
    log.info("=== Settlement complete ===")
    return stats


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "place"
    if mode == "settle":
        run_auto_settle()
    else:
        run_auto_place()
