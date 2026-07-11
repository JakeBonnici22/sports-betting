"""
Market signal generators for Betfair exchange trading.

Weight of Money (WoM):
    Compares the total £ available to back vs available to lay at the top N
    price levels. When one side significantly outweighs the other, it signals
    which direction the price is likely to move.

    WoM > back_threshold  → heavy backing pressure → price will shorten → BACK now
    WoM < lay_threshold   → heavy laying pressure  → price will drift  → LAY now
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PriceLevel:
    price: float
    size: float   # £ available at this price


@dataclass
class MarketSnapshot:
    """Parsed Betfair order book for one selection at one point in time."""
    market_id: str
    selection_id: int
    selection_name: str
    available_to_back: list  # [PriceLevel] sorted best first (lowest price)
    available_to_lay: list   # [PriceLevel] sorted best first (highest price)
    last_price_traded: Optional[float] = None
    total_matched: float = 0.0
    market_start_time: Optional[str] = None

    @property
    def best_back(self) -> Optional[float]:
        return self.available_to_back[0].price if self.available_to_back else None

    @property
    def best_lay(self) -> Optional[float]:
        return self.available_to_lay[0].price if self.available_to_lay else None

    @property
    def back_volume_top3(self) -> float:
        return sum(p.size for p in self.available_to_back[:3])

    @property
    def lay_volume_top3(self) -> float:
        return sum(p.size for p in self.available_to_lay[:3])


@dataclass
class WoMSignal:
    direction: str          # "BACK" | "LAY" | "NEUTRAL"
    wom_ratio: float        # back_vol / lay_vol
    best_back: Optional[float]
    best_lay: Optional[float]
    back_volume: float
    lay_volume: float
    confidence: str         # "HIGH" | "MEDIUM" | "LOW"


def evaluate_wom(
    snapshot: MarketSnapshot,
    back_threshold: float = 2.5,
    lay_threshold: float = 0.40,
    min_total_matched: float = 5_000.0,
    min_side_volume: float = 100.0,   # minimum £ on each side to trust signal
    depth: int = 3,
) -> WoMSignal:
    """
    Evaluate the WoM signal and return a trading directive.

    back_threshold: WoM >= this → back signal (default 2.5)
    lay_threshold:  WoM <= this → lay signal  (default 0.40)
    min_total_matched: ignore illiquid markets
    min_side_volume: ignore signals when either side has too little money
    """
    back_vol = sum(p.size for p in snapshot.available_to_back[:depth])
    lay_vol  = sum(p.size for p in snapshot.available_to_lay[:depth])

    neutral = WoMSignal(
        "NEUTRAL", 1.0,
        snapshot.best_back, snapshot.best_lay,
        back_vol, lay_vol, "LOW",
    )

    if snapshot.total_matched < min_total_matched:
        return neutral
    if back_vol < min_side_volume or lay_vol < min_side_volume:
        return neutral
    if snapshot.best_back is None or snapshot.best_lay is None:
        return neutral

    ratio = back_vol / lay_vol

    if ratio >= back_threshold:
        confidence = "HIGH" if ratio >= back_threshold * 1.5 else "MEDIUM"
        return WoMSignal("BACK", ratio, snapshot.best_back, snapshot.best_lay,
                         back_vol, lay_vol, confidence)

    if ratio <= lay_threshold:
        confidence = "HIGH" if ratio <= lay_threshold * 0.5 else "MEDIUM"
        return WoMSignal("LAY", ratio, snapshot.best_back, snapshot.best_lay,
                         back_vol, lay_vol, confidence)

    return WoMSignal("NEUTRAL", ratio, snapshot.best_back, snapshot.best_lay,
                     back_vol, lay_vol, "LOW")
