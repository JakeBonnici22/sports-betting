"""
Exchange trade position tracker.

A Position is one trade on a single selection — an entry leg (BACK or LAY)
plus optionally an exit leg (LAY or BACK) when we green up or stop out.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

BETFAIR_COMMISSION = 0.05  # 5% standard on net winnings


@dataclass
class Leg:
    side: str          # "BACK" or "LAY"
    price: float
    stake: float       # for BACK: money at risk; for LAY: backer's stake (your potential profit)
    bet_id: str
    matched: float = 0.0
    created_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def liability(self) -> float:
        """Max loss on this leg."""
        if self.side == "BACK":
            return self.matched
        return self.matched * (self.price - 1)


@dataclass
class Position:
    """One open or closed exchange trade."""
    market_id: str
    selection_id: int
    selection_name: str
    sport: str = "tennis"
    session_id: str = ""
    wom_ratio: float = 0.0
    wom_confidence: str = "MEDIUM"
    legs: list = field(default_factory=list)
    status: str = "open"    # open | greened | stopped | closed
    created_at: datetime = field(default_factory=datetime.utcnow)
    closed_at: Optional[datetime] = None

    # ── Accessors ─────────────────────────────────────────────────────────────

    @property
    def entry(self) -> Optional[Leg]:
        return self.legs[0] if self.legs else None

    @property
    def exit_leg(self) -> Optional[Leg]:
        return self.legs[1] if len(self.legs) > 1 else None

    @property
    def entry_side(self) -> Optional[str]:
        return self.entry.side if self.entry else None

    @property
    def entry_price(self) -> Optional[float]:
        return self.entry.price if self.entry else None

    @property
    def entry_stake(self) -> Optional[float]:
        return self.entry.stake if self.entry else None

    # ── P&L ──────────────────────────────────────────────────────────────────

    def _raw_pnl_if_wins(self) -> float:
        """P&L (gross) if this selection wins the event."""
        pnl = 0.0
        for leg in self.legs:
            if leg.side == "BACK":
                pnl += leg.matched * (leg.price - 1)
            else:
                pnl -= leg.matched * (leg.price - 1)
        return pnl

    def _raw_pnl_if_loses(self) -> float:
        """P&L (gross) if this selection loses the event."""
        pnl = 0.0
        for leg in self.legs:
            if leg.side == "BACK":
                pnl -= leg.matched
            else:
                pnl += leg.matched
        return pnl

    @property
    def pnl_if_wins(self) -> float:
        gross = self._raw_pnl_if_wins()
        return gross * (1 - BETFAIR_COMMISSION) if gross > 0 else gross

    @property
    def pnl_if_loses(self) -> float:
        return self._raw_pnl_if_loses()  # no commission on losses

    @property
    def worst_case_loss(self) -> float:
        return abs(min(self.pnl_if_wins, self.pnl_if_loses, 0))

    # ── Green-up calculation ──────────────────────────────────────────────────

    def green_up_stake(self, exit_price: float) -> float:
        """
        Lay/back stake needed at exit_price to equalize P&L in both outcomes.

        For BACK entry: lay at exit_price to lock profit.
            lay_stake = Σ(back_matched × back_price) / exit_price

        For LAY entry: back at exit_price to lock profit.
            back_stake = Σ(lay_matched × lay_price) / exit_price
        """
        if exit_price <= 1.0 or not self.legs:
            return 0.0

        total_back_returns = sum(
            l.matched * l.price for l in self.legs if l.side == "BACK"
        )
        total_lay_returns = sum(
            l.matched * l.price for l in self.legs if l.side == "LAY"
        )
        net = total_back_returns - total_lay_returns
        if net <= 0:
            return 0.0
        return round(net / exit_price, 2)

    def locked_pnl(self, exit_price: float) -> float:
        """Locked profit if we green up at exit_price (after commission)."""
        stake = self.green_up_stake(exit_price)
        if stake <= 0 or not self.entry:
            return 0.0

        # Entry was BACK → exit is LAY
        if self.entry_side == "BACK":
            total_back_stake = sum(l.matched for l in self.legs if l.side == "BACK")
            total_back_returns = sum(l.matched * l.price for l in self.legs if l.side == "BACK")
            gross = total_back_returns / exit_price - total_back_stake
        else:
            # Entry was LAY → exit is BACK
            total_lay_liability = sum(
                l.matched * (l.price - 1) for l in self.legs if l.side == "LAY"
            )
            if self.entry_price and self.entry_price > 1:
                gross = total_lay_liability * (1 / exit_price - 1 / self.entry_price) * exit_price
            else:
                gross = 0.0

        return round(gross * (1 - BETFAIR_COMMISSION), 4)
