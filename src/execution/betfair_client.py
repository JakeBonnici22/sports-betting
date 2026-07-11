"""
Betfair Exchange API client.

Wraps betfairlightweight to provide:
  - Non-interactive (certificate) login
  - Tennis market discovery by player names
  - Best back odds lookup
  - Back bet placement with slippage protection
  - Order status checks
  - Account balance reads

DELAY app key: suitable for pre-match betting (1s delay on streaming only;
placeOrders and listMarketBook work without delay).
"""

import os
import logging
import time
from difflib import SequenceMatcher
from typing import Optional

import betfairlightweight as bfl
from betfairlightweight.filters import (
    market_filter,
    price_projection,
    price_data,
    ex_best_offers_overrides,
)

log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

BETFAIR_USERNAME  = os.getenv("BETFAIR_USERNAME", "")
BETFAIR_APP_KEY   = os.getenv("BETFAIR_APP_KEY", "")
BETFAIR_CERT_PATH = os.getenv("BETFAIR_CERT_PATH", "")
BETFAIR_KEY_PATH  = os.getenv("BETFAIR_KEY_PATH", "")
BETFAIR_PASSWORD  = os.getenv("BETFAIR_PASSWORD", "")   # only for username/password login

# Tennis event type ID on Betfair
TENNIS_EVENT_TYPE_ID = "2"

# Name fuzzy-match threshold (0-1). 0.75 catches minor abbreviation differences.
NAME_MATCH_THRESHOLD = 0.75


# ── Client singleton ──────────────────────────────────────────────────────────

_client: Optional["BetfairClient"] = None


def get_client() -> "BetfairClient":
    """Return the singleton BetfairClient, creating it if needed."""
    global _client
    if _client is None:
        _client = BetfairClient()
    return _client


# ── Helpers ───────────────────────────────────────────────────────────────────

def _name_similarity(a: str, b: str) -> float:
    """Normalised string similarity between two player names."""
    a = a.lower().strip()
    b = b.lower().strip()
    return SequenceMatcher(None, a, b).ratio()


def _best_name_match(target: str, candidates: list[str]) -> Optional[str]:
    """Return the best matching candidate name, or None if below threshold."""
    best_score = 0.0
    best_name  = None
    for c in candidates:
        score = _name_similarity(target, c)
        if score > best_score:
            best_score = score
            best_name  = c
    return best_name if best_score >= NAME_MATCH_THRESHOLD else None


# ── BetfairClient ─────────────────────────────────────────────────────────────

class BetfairClient:
    """
    Thin wrapper around betfairlightweight.

    Supports two login modes:
      1. Certificate (non-interactive) — requires BETFAIR_CERT_PATH + BETFAIR_KEY_PATH
         Required for fully automated bots.
      2. Username/password (interactive) — simpler, session expires ~8h
         Used as fallback when certs are not yet configured.
    """

    def __init__(self):
        certs_ready = (
            BETFAIR_CERT_PATH
            and BETFAIR_KEY_PATH
            and os.path.exists(BETFAIR_CERT_PATH)
            and os.path.exists(BETFAIR_KEY_PATH)
        )

        if certs_ready:
            log.info("BetfairClient: using certificate (non-interactive) login")
            # betfairlightweight expects the directory containing .crt/.key, not the file
            certs_dir = os.path.dirname(BETFAIR_CERT_PATH)
            self._api = bfl.APIClient(
                username=BETFAIR_USERNAME,
                password=BETFAIR_PASSWORD,
                app_key=BETFAIR_APP_KEY,
                certs=certs_dir,
            )
        else:
            log.warning(
                "BetfairClient: SSL certs not found — using interactive login. "
                "Sessions expire every ~8h. Generate certs at developer.betfair.com "
                "for uninterrupted bot operation."
            )
            self._api = bfl.APIClient(
                username=BETFAIR_USERNAME,
                password=BETFAIR_PASSWORD,
                app_key=BETFAIR_APP_KEY,
            )

        self._login()

    def _login(self):
        try:
            self._api.login()
            log.info("Betfair: logged in successfully")
        except Exception as e:
            log.error(f"Betfair login failed: {e}")
            raise

    def _ensure_session(self):
        """Re-login if session has expired."""
        try:
            self._api.keep_alive()
        except Exception:
            log.warning("Betfair: session expired, re-logging in")
            self._login()

    # ── Account ──────────────────────────────────────────────────────────────

    def get_account_balance(self) -> float:
        """Return available balance in GBP."""
        self._ensure_session()
        funds = self._api.account.get_account_funds()
        return float(funds.available_to_bet_balance)

    # ── Market discovery ──────────────────────────────────────────────────────

    def find_tennis_market(
        self,
        player1: str,
        player2: str,
        match_date=None,
    ) -> tuple[Optional[str], Optional[int], Optional[int]]:
        """
        Find the Betfair Match Winner market for a given tennis match.

        Returns (market_id, p1_selection_id, p2_selection_id) or (None, None, None).

        Uses fuzzy name matching to handle minor spelling differences between
        our DB (from The Odds API) and Betfair runner names.
        """
        self._ensure_session()

        try:
            # Search for tennis match-winner markets in the next 3 days
            mf = market_filter(
                event_type_ids=[TENNIS_EVENT_TYPE_ID],
                market_type_codes=["MATCH_ODDS"],
                in_play_only=False,
            )
            markets = self._api.betting.list_market_catalogue(
                filter=mf,
                market_projection=["RUNNER_DESCRIPTION", "EVENT", "MARKET_START_TIME"],
                max_results=200,
            )
        except Exception as e:
            log.error(f"Betfair listMarketCatalogue failed: {e}")
            return None, None, None

        for market in markets:
            runner_names = [r.runner_name for r in market.runners]

            # Both players must match runners in this market
            p1_match = _best_name_match(player1, runner_names)
            p2_match = _best_name_match(player2, runner_names)

            if p1_match and p2_match and p1_match != p2_match:
                # Map matched names back to selection IDs
                runner_map = {r.runner_name: r.selection_id for r in market.runners}
                p1_sel = runner_map[p1_match]
                p2_sel = runner_map[p2_match]
                log.info(
                    f"Betfair market found: {market.market_id} | "
                    f"{player1}→'{p1_match}'(id={p1_sel}) "
                    f"{player2}→'{p2_match}'(id={p2_sel})"
                )
                return market.market_id, p1_sel, p2_sel

        log.warning(f"Betfair: no market found for {player1} vs {player2}")
        return None, None, None

    # ── Odds ──────────────────────────────────────────────────────────────────

    def get_best_back_odds(self, market_id: str, selection_id: int) -> Optional[float]:
        """
        Return the best available back price for a selection on the exchange.
        Returns None if no liquidity available.
        """
        self._ensure_session()
        try:
            pp = price_projection(
                price_data=["EX_BEST_OFFERS"],
                ex_best_offers_overrides=ex_best_offers_overrides(
                    best_prices_depth=3,
                    rollup_model="STAKE",
                ),
                virtualise=True,
            )
            books = self._api.betting.list_market_book(
                market_ids=[market_id],
                price_projection=pp,
            )
            if not books:
                return None
            book = books[0]
            for runner in book.runners:
                if runner.selection_id == selection_id:
                    back_prices = runner.ex.available_to_back
                    if back_prices:
                        return float(back_prices[0].price)  # best (lowest) back price
            return None
        except Exception as e:
            log.error(f"Betfair listMarketBook failed: {e}")
            return None

    # ── Order placement ───────────────────────────────────────────────────────

    def place_back_bet(
        self,
        market_id: str,
        selection_id: int,
        stake_gbp: float,
        min_odds: float,
    ) -> Optional[dict]:
        """
        Place a back bet on the exchange.

        Args:
            market_id:    Betfair market ID (e.g. '1.234567890')
            selection_id: Betfair runner selection ID
            stake_gbp:    Stake in GBP (will be rounded to 2dp)
            min_odds:     Minimum acceptable odds. If current best is below this,
                          the order is rejected (slippage protection).

        Returns dict with betId, matched odds, matched stake — or None on failure.
        """
        self._ensure_session()

        # Re-check live odds before placing (slippage guard)
        current_odds = self.get_best_back_odds(market_id, selection_id)
        if current_odds is None:
            log.warning(f"Betfair: no back liquidity for {market_id}/{selection_id}")
            return None
        if current_odds < min_odds:
            log.warning(
                f"Betfair: odds slipped below threshold "
                f"({current_odds:.2f} < {min_odds:.2f}) — order rejected"
            )
            return None

        stake_gbp = round(stake_gbp, 2)
        if stake_gbp < 2.00:
            # Betfair minimum bet is £2.00
            log.warning(f"Betfair: stake £{stake_gbp} below £2 minimum — skipped")
            return None

        try:
            instructions = [
                bfl.filters.limit_order(
                    selection_id=selection_id,
                    side="BACK",
                    order_type="LIMIT",
                    size=stake_gbp,
                    price=current_odds,        # place at current best price
                    persistence_type="LAPSE",  # cancel if unmatched at kick-off
                )
            ]
            result = self._api.betting.place_orders(
                market_id=market_id,
                instructions=instructions,
            )

            if result.status != "SUCCESS":
                log.error(
                    f"Betfair placeOrders failed: status={result.status} "
                    f"error={getattr(result, 'error_code', '?')}"
                )
                return None

            report = result.instruction_reports[0]
            if report.status != "SUCCESS":
                log.error(f"Betfair instruction failed: {report.error_code}")
                return None

            bet_id = report.bet_id
            matched = report.size_matched or 0.0
            avg_price = report.average_price_matched or current_odds

            log.info(
                f"Betfair: bet placed — id={bet_id} "
                f"market={market_id} sel={selection_id} "
                f"stake=£{matched:.2f} @{avg_price:.2f}"
            )
            return {
                "bet_id": bet_id,
                "market_id": market_id,
                "selection_id": selection_id,
                "requested_stake_gbp": stake_gbp,
                "matched_stake_gbp": float(matched),
                "requested_odds": current_odds,
                "matched_odds": float(avg_price),
            }

        except Exception as e:
            log.error(f"Betfair placeOrders exception: {e}")
            return None

    # ── Order management ──────────────────────────────────────────────────────

    def get_order_status(self, bet_id: str) -> Optional[dict]:
        """
        Return current status of an order: size_matched, size_settled, status.
        Returns None if order not found.
        """
        self._ensure_session()
        try:
            orders = self._api.betting.list_current_orders(bet_ids=[bet_id])
            if not orders.current_orders:
                return None
            o = orders.current_orders[0]
            return {
                "bet_id": o.bet_id,
                "status": o.status,             # EXECUTABLE / EXECUTION_COMPLETE
                "size_matched": float(o.size_matched or 0),
                "size_cancelled": float(o.size_cancelled or 0),
                "size_lapsed": float(o.size_lapsed or 0),
                "average_price_matched": float(o.bsp_liability or 0),
            }
        except Exception as e:
            log.error(f"Betfair listCurrentOrders failed: {e}")
            return None

    # ── Bulk market + odds fetch (for odds pipeline) ──────────────────────────

    def _catalogue_window(self, event_type_ids, code, w_start, w_end, depth=0):
        """List one market type over [w_start, w_end]; if Betfair returns
        TOO_MUCH_DATA (e.g. Wimbledon floods the window), recursively halve the
        time range (down to ~1h) so each call stays under the payload cap."""
        from datetime import timedelta
        mf = market_filter(
            event_type_ids=event_type_ids,
            market_type_codes=[code],
            market_start_time={"from": w_start.isoformat(), "to": w_end.isoformat()},
            in_play_only=False,
        )
        try:
            return self._api.betting.list_market_catalogue(
                filter=mf,
                market_projection=["RUNNER_DESCRIPTION", "EVENT", "MARKET_START_TIME"],
                max_results=1000,
            )
        except Exception as e:
            too_much = "TOO_MUCH_DATA" in str(e)
            if too_much and depth < 6 and (w_end - w_start) > timedelta(hours=1):
                mid = w_start + (w_end - w_start) / 2
                return (self._catalogue_window(event_type_ids, code, w_start, mid, depth + 1)
                        + self._catalogue_window(event_type_ids, code, mid, w_end, depth + 1))
            log.error(f"Betfair listMarketCatalogue failed for {code} [{w_start:%m-%d %H:%M}..{w_end:%m-%d %H:%M}]: {e}")
            return []

    def list_markets(
        self,
        event_type_ids: list[str],
        market_type_codes: list[str] | None = None,
        hours_ahead: int = 48,
    ) -> list[dict]:
        """
        Return all upcoming markets for the given Betfair event type IDs.
        Each dict: market_id, event_name, start_time, runners [{name, selection_id}]
        Fetched per market type and in adaptively-halved time windows so high-volume
        periods (e.g. Wimbledon) don't trip Betfair's TOO_MUCH_DATA payload cap.
        """
        self._ensure_session()
        from datetime import datetime, timezone, timedelta

        now     = datetime.now(timezone.utc)
        to_time = now + timedelta(hours=hours_ahead)
        codes   = market_type_codes or ["MATCH_ODDS"]

        result = []
        for code in codes:
            # seed with daily windows; _catalogue_window halves further on overflow
            w_start = now
            while w_start < to_time:
                w_end = min(w_start + timedelta(hours=24), to_time)
                for m in self._catalogue_window(event_type_ids, code, w_start, w_end):
                    result.append({
                        "market_id":   m.market_id,
                        "event_id":    m.event.id if m.event else None,
                        "event_name":  m.event.name if m.event else "",
                        "market_type": code,
                        "start_time":  m.market_start_time,
                        "runners": [
                            {"name": r.runner_name, "selection_id": r.selection_id}
                            for r in (m.runners or [])
                        ],
                    })
                w_start = w_end
        log.info(f"Betfair: listed {len(result)} markets for event types {event_type_ids}")
        return result

    def fetch_market_odds(
        self,
        market_ids: list[str],
        min_matched_gbp: float = 200.0,
    ) -> dict[str, list[dict]]:
        """
        Bulk-fetch best available back price for every runner across all market_ids.
        Batches 40 markets per listMarketBook call (Betfair hard limit).
        Markets with total matched volume < min_matched_gbp are skipped (illiquid).
        Returns {market_id: [{selection_id, back_price}]}
        """
        self._ensure_session()
        result: dict[str, list[dict]] = {}

        pp = price_projection(
            price_data=["EX_BEST_OFFERS"],
            ex_best_offers_overrides=ex_best_offers_overrides(
                best_prices_depth=1,
                rollup_model="STAKE",
            ),
            virtualise=True,
        )

        for i in range(0, len(market_ids), 40):
            batch = market_ids[i : i + 40]
            try:
                books = self._api.betting.list_market_book(
                    market_ids=batch,
                    price_projection=pp,
                )
                for book in books:
                    # Skip illiquid markets
                    total_matched = float(getattr(book, "total_matched", 0) or 0)
                    if total_matched < min_matched_gbp:
                        log.debug(
                            f"Betfair: skipping illiquid market {book.market_id} "
                            f"(matched=£{total_matched:.0f} < £{min_matched_gbp:.0f})"
                        )
                        continue

                    runners = []
                    for runner in book.runners:
                        if runner.status != "ACTIVE":
                            continue
                        back = runner.ex.available_to_back if runner.ex else []
                        price = float(back[0].price) if back else None
                        if price:
                            runners.append({
                                "selection_id": runner.selection_id,
                                "back_price":   price,
                            })
                    result[book.market_id] = runners
            except Exception as e:
                log.error(f"Betfair listMarketBook batch {i//40+1} failed: {e}")

        return result

    def fetch_market_results(self, market_ids: list[str]) -> dict:
        """For each CLOSED market, return {selection_id: status} where status is
        WINNER / LOSER / REMOVED. Open / unsettled markets are omitted (retried
        later). A CLOSED market with no WINNER (all runners REMOVED) is a void
        (walkover / abandoned); the caller returns the stake.
        """
        self._ensure_session()
        results: dict = {}
        for i in range(0, len(market_ids), 40):
            batch = market_ids[i:i + 40]
            try:
                books = self._api.betting.list_market_book(market_ids=batch)
                for book in books:
                    if getattr(book, "status", "") != "CLOSED":
                        continue
                    results[book.market_id] = {
                        r.selection_id: getattr(r, "status", "")
                        for r in (book.runners or [])
                    }
            except Exception as e:
                log.error(f"Betfair listMarketBook (results) failed: {e}")
        return results

    def place_lay_bet(
        self,
        market_id: str,
        selection_id: int,
        backer_stake_gbp: float,
        max_lay_price: float,
    ) -> Optional[dict]:
        """
        Place a lay order on the exchange.

        Args:
            backer_stake_gbp: The backer's stake (what you accept). Your
                              liability = backer_stake × (price - 1).
            max_lay_price:    Maximum price to lay at (slippage protection).

        Returns dict with betId, matched_odds, matched_stake_gbp — or None.
        """
        self._ensure_session()

        current_lay = None
        try:
            pp = price_projection(
                price_data=["EX_BEST_OFFERS"],
                ex_best_offers_overrides=ex_best_offers_overrides(
                    best_prices_depth=1, rollup_model="STAKE",
                ),
                virtualise=True,
            )
            books = self._api.betting.list_market_book(
                market_ids=[market_id], price_projection=pp,
            )
            if books:
                for runner in books[0].runners:
                    if runner.selection_id == selection_id:
                        lay = runner.ex.available_to_lay if runner.ex else []
                        if lay:
                            current_lay = float(lay[0].price)
                        break
        except Exception as e:
            log.error(f"Betfair lay price check failed: {e}")
            return None

        if current_lay is None:
            log.warning(f"Betfair: no lay liquidity for {market_id}/{selection_id}")
            return None
        if current_lay > max_lay_price:
            log.warning(
                f"Betfair: lay price {current_lay:.2f} > max {max_lay_price:.2f} — rejected"
            )
            return None

        backer_stake_gbp = round(backer_stake_gbp, 2)
        if backer_stake_gbp < 2.00:
            log.warning(f"Betfair: lay size £{backer_stake_gbp} below £2 minimum — skipped")
            return None

        try:
            instructions = [
                bfl.filters.limit_order(
                    selection_id=selection_id,
                    side="LAY",
                    order_type="LIMIT",
                    size=backer_stake_gbp,
                    price=current_lay,
                    persistence_type="LAPSE",
                )
            ]
            result = self._api.betting.place_orders(
                market_id=market_id,
                instructions=instructions,
            )
            if result.status != "SUCCESS":
                log.error(f"Betfair lay placeOrders failed: {result.status}")
                return None

            report = result.instruction_reports[0]
            if report.status != "SUCCESS":
                log.error(f"Betfair lay instruction failed: {report.error_code}")
                return None

            bet_id = report.bet_id
            matched = report.size_matched or 0.0
            avg_price = report.average_price_matched or current_lay

            log.info(
                f"Betfair: LAY placed — id={bet_id} "
                f"market={market_id} sel={selection_id} "
                f"size=£{matched:.2f} @{avg_price:.2f} "
                f"liability=£{matched * (avg_price - 1):.2f}"
            )
            return {
                "bet_id": bet_id,
                "market_id": market_id,
                "selection_id": selection_id,
                "requested_stake_gbp": backer_stake_gbp,
                "matched_stake_gbp": float(matched),
                "requested_odds": current_lay,
                "matched_odds": float(avg_price),
            }

        except Exception as e:
            log.error(f"Betfair lay placeOrders exception: {e}")
            return None

    def cancel_order(self, market_id: str, bet_id: str) -> bool:
        """Cancel an unmatched order. Returns True on success."""
        self._ensure_session()
        try:
            result = self._api.betting.cancel_orders(
                market_id=market_id,
                instructions=[bfl.filters.cancel_instruction(bet_id=bet_id)],
            )
            success = result.status == "SUCCESS"
            if success:
                log.info(f"Betfair: cancelled order {bet_id}")
            else:
                log.warning(f"Betfair: cancel failed for {bet_id}: {result.status}")
            return success
        except Exception as e:
            log.error(f"Betfair cancelOrders exception: {e}")
            return False
