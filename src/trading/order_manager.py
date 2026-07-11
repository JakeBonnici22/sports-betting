"""
Order management for exchange trading: entry (back/lay) and green-up.
"""

import logging
from typing import Optional

from src.trading.position import Position, Leg

log = logging.getLogger(__name__)


def place_entry(
    client,
    position: Position,
    side: str,
    price: float,
    stake_gbp: float,
) -> Optional[str]:
    """
    Place an entry order and attach the leg to the position.
    Returns bet_id on success, None on failure.

    For BACK:  stake_gbp is the amount at risk.
    For LAY:   stake_gbp is the backer's stake (your potential profit if selection loses).
               Your liability = stake_gbp × (price - 1).
    """
    if side == "BACK":
        result = client.place_back_bet(
            market_id=position.market_id,
            selection_id=position.selection_id,
            stake_gbp=stake_gbp,
            min_odds=round(price * 0.97, 2),  # 3% slippage tolerance
        )
    else:
        result = client.place_lay_bet(
            market_id=position.market_id,
            selection_id=position.selection_id,
            backer_stake_gbp=stake_gbp,
            max_lay_price=round(price * 1.03, 2),
        )

    if not result:
        return None

    leg = Leg(
        side=side,
        price=result["matched_odds"],
        stake=result["matched_stake_gbp"],
        bet_id=result["bet_id"],
        matched=result["matched_stake_gbp"],
    )
    position.legs.append(leg)
    log.info(
        f"Entry {side}: {position.selection_name} @{leg.price:.3f} "
        f"stake=£{leg.stake:.2f} bet_id={leg.bet_id}"
    )
    return leg.bet_id


def green_up(
    client,
    position: Position,
    exit_price: float,
    min_profit_gbp: float = 0.20,
) -> bool:
    """
    Place the exit order to lock profit across both outcomes.

    BACK entry → lay at exit_price.
    LAY entry  → back at exit_price.

    Returns True if the exit order was placed (even if P&L is negative — for stop-loss).
    """
    exit_stake = position.green_up_stake(exit_price)
    locked = position.locked_pnl(exit_price)

    if locked < min_profit_gbp and min_profit_gbp >= 0:
        log.debug(
            f"Green-up skipped ({position.selection_name}): "
            f"locked=£{locked:.2f} < min=£{min_profit_gbp:.2f}"
        )
        return False

    exit_side = "LAY" if position.entry_side == "BACK" else "BACK"

    if exit_side == "LAY":
        result = client.place_lay_bet(
            market_id=position.market_id,
            selection_id=position.selection_id,
            backer_stake_gbp=exit_stake,
            max_lay_price=round(exit_price * 1.02, 2),
        )
    else:
        result = client.place_back_bet(
            market_id=position.market_id,
            selection_id=position.selection_id,
            stake_gbp=exit_stake,
            min_odds=round(exit_price * 0.98, 2),
        )

    if not result:
        log.warning(f"Green-up order failed for {position.selection_name}")
        return False

    leg = Leg(
        side=exit_side,
        price=result["matched_odds"],
        stake=result["matched_stake_gbp"],
        bet_id=result["bet_id"],
        matched=result["matched_stake_gbp"],
    )
    position.legs.append(leg)
    log.info(
        f"Green-up {exit_side}: {position.selection_name} @{leg.price:.3f} "
        f"stake=£{leg.stake:.2f} locked=£{locked:.2f} bet_id={leg.bet_id}"
    )
    return True
