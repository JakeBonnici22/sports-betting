"""
Betfair Exchange Trader — Weight of Money pre-match strategy.

Discovers liquid tennis/soccer MATCH_ODDS markets opening within
TRADE_HOURS_BEFORE hours, monitors the order book for WoM imbalances,
and enters back-to-lay or lay-to-back trades to capture price movement.

Environment variables (with defaults):
    TRADE_BANKROLL_GBP      200     Total trading capital
    TRADE_STAKE_GBP         5       Stake per trade entry
    TRADE_TARGET_PCT        0.12    Green up when locked P&L >= X% of stake
    TRADE_STOP_LOSS_PCT     0.06    Close at loss when unrealised loss >= X% of stake
    TRADE_MAX_OPEN          5       Max concurrent open positions
    TRADE_POLL_SEC          5       Seconds between price polls
    TRADE_HOURS_BEFORE      4       Hours ahead to scan markets
    WOM_BACK_THRESHOLD      2.5     WoM >= this triggers BACK entry
    WOM_LAY_THRESHOLD       0.40    WoM <= this triggers LAY entry
    MIN_MARKET_MATCHED      5000    Skip markets with less than £X matched
    TRADE_MIN_ODDS          1.20    Don't trade below this price
    TRADE_MAX_ODDS          5.00    Don't trade above this price
    TRADE_ENABLED           false   Master switch
"""

import asyncio
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional

import psycopg2

from src.execution.betfair_client import get_client
from src.trading.signals import MarketSnapshot, PriceLevel, evaluate_wom
from src.trading.position import Position
from src.trading.order_manager import place_entry, green_up

log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

TRADE_BANKROLL_GBP  = float(os.getenv("TRADE_BANKROLL_GBP", "200"))
TRADE_STAKE_GBP     = float(os.getenv("TRADE_STAKE_GBP", "5"))
TRADE_TARGET_PCT    = float(os.getenv("TRADE_TARGET_PCT", "0.12"))
TRADE_STOP_LOSS_PCT = float(os.getenv("TRADE_STOP_LOSS_PCT", "0.06"))
TRADE_MAX_OPEN      = int(os.getenv("TRADE_MAX_OPEN", "5"))
TRADE_POLL_SEC      = int(os.getenv("TRADE_POLL_SEC", "5"))
TRADE_HOURS_BEFORE  = float(os.getenv("TRADE_HOURS_BEFORE", "4"))
WOM_BACK_THRESHOLD  = float(os.getenv("WOM_BACK_THRESHOLD", "2.5"))
WOM_LAY_THRESHOLD   = float(os.getenv("WOM_LAY_THRESHOLD", "0.40"))
MIN_MARKET_MATCHED  = float(os.getenv("MIN_MARKET_MATCHED", "5000"))
TRADE_MIN_ODDS      = float(os.getenv("TRADE_MIN_ODDS", "1.20"))
TRADE_MAX_ODDS      = float(os.getenv("TRADE_MAX_ODDS", "5.00"))
TRADE_ENABLED       = os.getenv("TRADE_ENABLED", "false").lower() == "true"
DATABASE_URL        = os.getenv("DATABASE_URL", "")

SPORT_IDS = {"tennis": "2", "soccer": "1"}

# Global session tracker (for API to read status)
_active_session: Optional["TradingSession"] = None
_session_lock = threading.Lock()


def get_active_session() -> Optional["TradingSession"]:
    return _active_session


# ── Snapshot parsing ──────────────────────────────────────────────────────────

def _parse_book(book, runner_names: dict) -> list:
    """Convert a betfairlightweight MarketBook into MarketSnapshot objects."""
    snaps = []
    total_matched = float(getattr(book, "total_matched", 0) or 0)
    for runner in book.runners:
        if runner.status != "ACTIVE":
            continue
        sel_id = runner.selection_id
        name = runner_names.get(sel_id, str(sel_id))
        back = [
            PriceLevel(p.price, p.size)
            for p in (runner.ex.available_to_back or [])[:5]
        ]
        lay = [
            PriceLevel(p.price, p.size)
            for p in (runner.ex.available_to_lay or [])[:5]
        ]
        lpt = getattr(runner, "last_price_traded", None)
        snaps.append(MarketSnapshot(
            market_id=book.market_id,
            selection_id=sel_id,
            selection_name=name,
            available_to_back=back,
            available_to_lay=lay,
            last_price_traded=float(lpt) if lpt else None,
            total_matched=total_matched,
        ))
    return snaps


# ── Trading session ───────────────────────────────────────────────────────────

class TradingSession:

    def __init__(self):
        self.session_id = str(uuid.uuid4())[:8]
        self.client = get_client()
        self.positions: dict[str, Position] = {}   # pos_key → Position
        self.traded_markets: set[str] = set()       # one position per market
        self.runner_names: dict[str, dict] = {}     # market_id → {sel_id → name}
        self.total_locked_pnl: float = 0.0
        self.trade_count: int = 0
        self.started_at = datetime.utcnow()
        self._db_session_id: Optional[int] = None
        self._running = True

        self._init_db_session()

    def stop(self):
        self._running = False

    # ── DB helpers ────────────────────────────────────────────────────────────

    def _get_conn(self):
        return psycopg2.connect(DATABASE_URL)

    def _init_db_session(self):
        if not DATABASE_URL:
            return
        try:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO trading_sessions (session_id, started_at, status)
                VALUES (%s, NOW(), 'running') RETURNING id
            """, (self.session_id,))
            self._db_session_id = cur.fetchone()[0]
            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            log.error(f"DB session init failed: {e}")

    def _save_trade(self, pos: Position, outcome: str, locked_pnl: float):
        if not DATABASE_URL or not pos.legs:
            return
        entry = pos.legs[0]
        exit_leg = pos.legs[1] if len(pos.legs) > 1 else None
        try:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO trades (
                    session_id, market_id, selection_id, selection_name, sport,
                    entry_side, entry_price, entry_stake_gbp, entry_bet_id,
                    exit_side, exit_price, exit_stake_gbp, exit_bet_id,
                    outcome, locked_pnl_gbp,
                    wom_ratio, wom_confidence,
                    created_at, closed_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW())
            """, (
                self.session_id,
                pos.market_id, pos.selection_id, pos.selection_name, pos.sport,
                entry.side, entry.price, entry.stake, entry.bet_id,
                exit_leg.side if exit_leg else None,
                exit_leg.price if exit_leg else None,
                exit_leg.stake if exit_leg else None,
                exit_leg.bet_id if exit_leg else None,
                outcome, round(locked_pnl, 4),
                round(pos.wom_ratio, 4), pos.wom_confidence,
                pos.created_at,
            ))
            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            log.error(f"Trade save failed: {e}")

    def _update_session_stats(self):
        if not DATABASE_URL or not self._db_session_id:
            return
        try:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("""
                UPDATE trading_sessions
                SET total_trades=%s, total_pnl_gbp=%s
                WHERE id=%s
            """, (self.trade_count, round(self.total_locked_pnl, 4), self._db_session_id))
            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            log.debug(f"Session stat update failed: {e}")

    def _close_session(self):
        if not DATABASE_URL or not self._db_session_id:
            return
        try:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.execute("""
                UPDATE trading_sessions
                SET ended_at=NOW(), status='completed',
                    total_trades=%s, total_pnl_gbp=%s
                WHERE id=%s
            """, (self.trade_count, round(self.total_locked_pnl, 4), self._db_session_id))
            conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            log.debug(f"Session close failed: {e}")

    # ── Market discovery ──────────────────────────────────────────────────────

    def discover_markets(self) -> list:
        markets = []
        for sport, event_type_id in SPORT_IDS.items():
            try:
                found = self.client.list_markets(
                    event_type_ids=[event_type_id],
                    market_type_codes=["MATCH_ODDS"],
                    hours_ahead=int(TRADE_HOURS_BEFORE),
                )
            except Exception as e:
                log.error(f"Market discovery failed ({sport}): {e}")
                continue

            for m in found:
                # Cache runner names
                mid = m["market_id"]
                self.runner_names.setdefault(mid, {})
                for r in m.get("runners", []):
                    self.runner_names[mid][r["selection_id"]] = r["name"]
                markets.append({**m, "sport": sport})

        return markets

    # ── Snapshot fetch ────────────────────────────────────────────────────────

    def _fetch_snapshots(self, market_ids: list) -> dict:
        if not market_ids:
            return {}

        from betfairlightweight.filters import (
            price_projection, price_data, ex_best_offers_overrides,
        )
        pp = price_projection(
            price_data=["EX_BEST_OFFERS"],
            ex_best_offers_overrides=ex_best_offers_overrides(
                best_prices_depth=5, rollup_model="STAKE",
            ),
            virtualise=True,
        )

        result = {}
        self.client._ensure_session()
        for i in range(0, len(market_ids), 40):
            batch = market_ids[i:i+40]
            try:
                books = self.client._api.betting.list_market_book(
                    market_ids=batch, price_projection=pp,
                )
                for book in books:
                    rnames = self.runner_names.get(book.market_id, {})
                    result[book.market_id] = _parse_book(book, rnames)
            except Exception as e:
                log.error(f"Snapshot fetch error: {e}")
        return result

    # ── Position management ───────────────────────────────────────────────────

    def _manage_positions(self, snapshots: dict):
        target = TRADE_STAKE_GBP * TRADE_TARGET_PCT
        stop   = TRADE_STAKE_GBP * TRADE_STOP_LOSS_PCT

        for pos_key in list(self.positions):
            pos = self.positions[pos_key]
            snaps = snapshots.get(pos.market_id, [])
            snap = next((s for s in snaps if s.selection_id == pos.selection_id), None)
            if not snap:
                continue

            # Exit price is the opposite side from our entry
            exit_price = snap.best_lay if pos.entry_side == "BACK" else snap.best_back
            if not exit_price:
                continue

            locked = pos.locked_pnl(exit_price)
            worst_loss = pos.worst_case_loss

            if locked >= target:
                log.info(
                    f"Target hit — {pos.selection_name}: "
                    f"locked=£{locked:.2f} target=£{target:.2f}"
                )
                if green_up(self.client, pos, exit_price, min_profit_gbp=0.05):
                    pos.status = "greened"
                    pos.closed_at = datetime.utcnow()
                    self.total_locked_pnl += locked
                    self.trade_count += 1
                    self._save_trade(pos, "greened", locked)
                    del self.positions[pos_key]

            elif worst_loss >= stop:
                log.warning(
                    f"Stop-loss — {pos.selection_name}: "
                    f"loss=£{worst_loss:.2f} stop=£{stop:.2f}"
                )
                if green_up(self.client, pos, exit_price, min_profit_gbp=-9999):
                    pos.status = "stopped"
                    pos.closed_at = datetime.utcnow()
                    self.total_locked_pnl += locked  # likely negative
                    self.trade_count += 1
                    self._save_trade(pos, "stopped", locked)
                    del self.positions[pos_key]

    def _try_enter(self, snapshots: dict, markets: list):
        if len(self.positions) >= TRADE_MAX_OPEN:
            return

        for market in markets:
            mid = market["market_id"]
            if mid in self.traded_markets:
                continue

            for snap in snapshots.get(mid, []):
                if snap.best_back is None or snap.best_lay is None:
                    continue
                if not (TRADE_MIN_ODDS <= snap.best_back <= TRADE_MAX_ODDS):
                    continue

                sig = evaluate_wom(
                    snap,
                    back_threshold=WOM_BACK_THRESHOLD,
                    lay_threshold=WOM_LAY_THRESHOLD,
                    min_total_matched=MIN_MARKET_MATCHED,
                )

                if sig.direction == "NEUTRAL" or sig.confidence == "LOW":
                    continue

                pos_key = f"{mid}:{snap.selection_id}"
                if pos_key in self.positions:
                    continue

                pos = Position(
                    market_id=mid,
                    selection_id=snap.selection_id,
                    selection_name=snap.selection_name,
                    sport=market.get("sport", "tennis"),
                    session_id=self.session_id,
                    wom_ratio=sig.wom_ratio,
                    wom_confidence=sig.confidence,
                )

                entry_price = snap.best_back if sig.direction == "BACK" else snap.best_lay
                bet_id = place_entry(
                    self.client, pos,
                    side=sig.direction,
                    price=entry_price,
                    stake_gbp=TRADE_STAKE_GBP,
                )
                if bet_id:
                    self.positions[pos_key] = pos
                    self.traded_markets.add(mid)
                    log.info(
                        f"Entered {sig.direction} on {snap.selection_name} "
                        f"@{entry_price:.3f} WoM={sig.wom_ratio:.2f} [{sig.confidence}]"
                    )
                    if len(self.positions) >= TRADE_MAX_OPEN:
                        return

    def _close_all(self, reason: str = "closed"):
        """Green up all open positions at current market price (session end)."""
        if not self.positions:
            return
        market_ids = list({p.market_id for p in self.positions.values()})
        snapshots = self._fetch_snapshots(market_ids)

        for pos_key in list(self.positions):
            pos = self.positions[pos_key]
            snaps = snapshots.get(pos.market_id, [])
            snap = next((s for s in snaps if s.selection_id == pos.selection_id), None)
            if snap:
                exit_price = snap.best_lay if pos.entry_side == "BACK" else snap.best_back
                if exit_price:
                    locked = pos.locked_pnl(exit_price)
                    green_up(self.client, pos, exit_price, min_profit_gbp=-9999)
                    self.total_locked_pnl += locked
                    self.trade_count += 1
                    self._save_trade(pos, reason, locked)
            del self.positions[pos_key]

    # ── Main loop ─────────────────────────────────────────────────────────────

    async def run(self, duration_minutes: int = 180):
        global _active_session
        deadline = time.monotonic() + duration_minutes * 60

        log.info(
            f"=== Trading session {self.session_id} started | "
            f"bankroll=£{TRADE_BANKROLL_GBP} stake=£{TRADE_STAKE_GBP} "
            f"max_open={TRADE_MAX_OPEN} duration={duration_minutes}m ==="
        )

        poll = 0
        while self._running and time.monotonic() < deadline:
            try:
                markets = self.discover_markets()
                open_market_ids = list({p.market_id for p in self.positions.values()})
                all_ids = list({m["market_id"] for m in markets} | set(open_market_ids))

                snapshots = self._fetch_snapshots(all_ids)
                self._manage_positions(snapshots)
                self._try_enter(snapshots, markets)

                poll += 1
                if poll % 12 == 0:  # log summary every minute
                    log.info(
                        f"Session {self.session_id}: "
                        f"open={len(self.positions)} "
                        f"trades={self.trade_count} "
                        f"locked_pnl=£{self.total_locked_pnl:.2f}"
                    )
                    self._update_session_stats()

            except Exception as e:
                log.error(f"Trading loop error: {e}", exc_info=True)

            await asyncio.sleep(TRADE_POLL_SEC)

        log.info("Session ending — closing all open positions")
        self._close_all(reason="session_end")
        self._close_session()

        log.info(
            f"=== Session {self.session_id} complete: "
            f"{self.trade_count} trades, "
            f"locked P&L=£{self.total_locked_pnl:.2f} ==="
        )

        with _session_lock:
            if _active_session is self:
                _active_session = None


# ── Public entry points ───────────────────────────────────────────────────────

def run_trading_session(duration_minutes: int = 180):
    """
    Start a trading session in a background thread (non-blocking).
    Called from the scheduler.  Returns immediately.
    """
    global _active_session

    if not TRADE_ENABLED:
        log.info("TRADE_ENABLED=false — trading session skipped")
        return

    with _session_lock:
        if _active_session is not None:
            log.warning("Trading session already running — skipping new session")
            return

    def _worker():
        global _active_session
        try:
            session = TradingSession()
            with _session_lock:
                _active_session = session
            asyncio.run(session.run(duration_minutes=duration_minutes))
        except Exception as e:
            log.error(f"Trading session error: {e}", exc_info=True)
        finally:
            with _session_lock:
                _active_session = None

    t = threading.Thread(target=_worker, daemon=True, name="trading-session")
    t.start()
    log.info(f"Trading session thread started (duration={duration_minutes}m)")


def stop_trading_session():
    """Signal the active session to stop and close all positions."""
    with _session_lock:
        if _active_session:
            _active_session.stop()
            log.info("Stop signal sent to active trading session")
