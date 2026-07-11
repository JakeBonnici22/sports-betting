"""
Telegram alerts for live bet placement and settlement.

Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in your .env to enable.
If either is missing, all alert calls are silent no-ops.

Get a bot token: message @BotFather on Telegram, create a bot.
Get your chat ID: message @userinfobot on Telegram.
"""

import os
import logging
import urllib.request
import urllib.parse
import json

log = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

_ENABLED = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


def _send(text: str) -> None:
    """Send a plain-text message via Telegram Bot API. Silent on failure."""
    if not _ENABLED:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = json.dumps({
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "HTML",
        }).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                log.warning(f"Telegram alert HTTP {resp.status}")
    except Exception as e:
        log.warning(f"Telegram alert failed: {e}")


def alert_bet_placed(selection: str, odds: float, stake_gbp: float,
                     adj_edge: float, bet_id: str) -> None:
    """Alert sent immediately after a live bet is placed."""
    _send(
        f"🟢 <b>LIVE BET PLACED</b>\n"
        f"  Selection: {selection}\n"
        f"  Odds: {odds:.2f}\n"
        f"  Stake: £{stake_gbp:.2f}\n"
        f"  Adj. Edge: {adj_edge:+.1%}\n"
        f"  Bet ID: <code>{bet_id}</code>"
    )


def alert_bet_settled(selection: str, status: str, pnl_gbp: float,
                      clv: float | None, bet_id: str) -> None:
    """Alert sent when a live bet is settled."""
    emoji = "✅" if status == "won" else "❌"
    clv_str = f"\n  CLV: {clv:+.1%}" if clv is not None else ""
    _send(
        f"{emoji} <b>LIVE BET SETTLED</b>\n"
        f"  Selection: {selection}\n"
        f"  Result: {status.upper()}\n"
        f"  P&L: £{pnl_gbp:+.2f}{clv_str}\n"
        f"  Bet ID: <code>{bet_id}</code>"
    )


def alert_error(context: str, message: str) -> None:
    """Alert for critical errors in live trading."""
    _send(f"⚠️ <b>LIVE TRADING ERROR</b>\n  Context: {context}\n  {message}")
