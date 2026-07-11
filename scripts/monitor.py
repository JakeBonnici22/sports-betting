#!/usr/bin/env python3
"""
Trading Cycle Monitor
=====================
Polls the betting API and prints a real-time dashboard showing:
  - Bankroll state
  - Open bets
  - Today's P&L
  - Recent settlement events
  - Model performance
  - Live cycle log

Usage:
    # Against local API (docker-compose up):
    python scripts/monitor.py

    # Against a custom host:
    API_URL=http://localhost:8000 python scripts/monitor.py

    # Refresh every 30s instead of 60s:
    python scripts/monitor.py --interval 30

    # Run one snapshot and exit:
    python scripts/monitor.py --once
"""

import os
import sys
import time
import json
import argparse
import signal
from datetime import datetime, timezone

try:
    import requests
except ImportError:
    print("requests not installed — run: pip install requests")
    sys.exit(1)

API_URL = os.getenv("API_URL", "http://localhost:8000")
DEFAULT_INTERVAL = 60  # seconds

# ANSI colours
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BLUE   = "\033[94m"
WHITE  = "\033[97m"

_running = True


def _sigint(sig, frame):
    global _running
    _running = False
    print(f"\n{DIM}Monitor stopped.{RESET}")
    sys.exit(0)


signal.signal(signal.SIGINT, _sigint)


# ── HTTP helpers ───────────────────────────────────────────────────────────────

def get(endpoint: str, params: dict = None, timeout: int = 10):
    try:
        resp = requests.get(f"{API_URL}{endpoint}", params=params, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
        return None
    except requests.exceptions.ConnectionError:
        return None
    except Exception:
        return None


# ── Formatting helpers ─────────────────────────────────────────────────────────

def pnl_colour(val: float) -> str:
    if val > 0:
        return f"{GREEN}+{val:.2f}{RESET}"
    elif val < 0:
        return f"{RED}{val:.2f}{RESET}"
    return f"{DIM}{val:.2f}{RESET}"


def pct_colour(val: float) -> str:
    if val > 0:
        return f"{GREEN}+{val:.2f}%{RESET}"
    elif val < 0:
        return f"{RED}{val:.2f}%{RESET}"
    return f"{DIM}{val:.2f}%{RESET}"


def conf_badge(conf: str) -> str:
    badges = {
        "HIGH":   f"{GREEN}●HIGH  {RESET}",
        "MEDIUM": f"{YELLOW}●MED   {RESET}",
        "LOW":    f"{DIM}●LOW   {RESET}",
    }
    return badges.get(conf or "", f"{DIM}●{conf:6}{RESET}")


def hr(char="─", width=72):
    return f"{DIM}{char * width}{RESET}"


def section(title: str) -> str:
    pad = (68 - len(title)) // 2
    return f"{BOLD}{BLUE}{'─'*pad} {title} {'─'*pad}{RESET}"


# ── Display sections ───────────────────────────────────────────────────────────

def show_header(healthy: bool):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = f"{GREEN}● LIVE{RESET}" if healthy else f"{RED}● OFFLINE{RESET}"
    print(f"\n{BOLD}{'='*72}{RESET}")
    print(f"  {BOLD}{CYAN}SPORTS BETTING — TRADING CYCLE MONITOR{RESET}  {status}  {DIM}{now}{RESET}")
    print(f"{BOLD}{'='*72}{RESET}")


def show_bankroll(data: dict):
    if not data:
        print(f"  {RED}Bankroll unavailable{RESET}")
        return

    b = data
    print(section("BANKROLL"))
    print(f"  Starting:       {b.get('starting_bankroll', 0):>10.2f} u")
    print(f"  Current:        {BOLD}{b.get('current_balance', 0):>10.2f} u{RESET}   "
          f"ROI: {pct_colour(float(b.get('roi_pct', 0)))}")
    print(f"  Settled P&L:    {pnl_colour(float(b.get('settled_pnl', 0))):>10}      "
          f"Open exposure: {b.get('open_exposure', 0):.2f} u")
    print(f"  Available:      {b.get('available_balance', 0):>10.2f} u   "
          f"Open bets: {BOLD}{b.get('open_bet_count', 0)}{RESET}")
    print(f"  Today staked:   {b.get('today_exposure', 0):>10.2f} u")


def show_open_bets(data: dict):
    if not data:
        print(f"  {RED}Open bets unavailable{RESET}")
        return

    bets = data.get("open_bets", [])
    print(section(f"OPEN BETS  ({len(bets)})"))

    if not bets:
        print(f"  {DIM}No open positions{RESET}")
        return

    hdr = f"  {'Conf':<8} {'Sport':<8} {'Selection':<22} {'Odds':>6} {'Stake':>7} {'Edge':>7} {'Match Date'}"
    print(f"{DIM}{hdr}{RESET}")
    print(f"  {hr('·', 70)}")

    for b in bets[:15]:  # cap display at 15
        conf   = b.get("confidence") or "?"
        sport  = (b.get("sport") or "").upper()[:6]
        sel    = (b.get("selection") or "")[:21]
        odds   = float(b.get("odds") or 0)
        stake  = float(b.get("stake_units") or 0)
        edge   = float(b.get("value_edge") or 0)
        mdate  = str(b.get("match_date") or "")[:16]

        edge_str = f"{edge*100:+.1f}%" if edge else "  ?"
        print(f"  {conf_badge(conf)} {sport:<8} {sel:<22} {odds:>6.2f} {stake:>7.2f}u {edge_str:>7} {DIM}{mdate}{RESET}")

    if len(bets) > 15:
        print(f"  {DIM}... and {len(bets)-15} more{RESET}")


def show_todays_pnl(pnl_data: dict):
    if not pnl_data:
        print(f"  {RED}P&L data unavailable{RESET}")
        return

    overall = pnl_data.get("overall", {})
    by_sport = pnl_data.get("by_sport", [])
    by_conf  = pnl_data.get("by_confidence", {})

    print(section("TODAY'S P&L  (30d window)"))

    total_bets = overall.get("total_bets") or 0
    won        = overall.get("won") or 0
    lost       = overall.get("lost") or 0
    pending    = overall.get("pending") or 0
    staked     = float(overall.get("total_staked") or 0)
    pnl        = float(overall.get("total_pnl") or 0)
    roi        = float(overall.get("roi_pct") or 0)

    win_rate = f"{won/max(won+lost,1)*100:.0f}%" if (won + lost) > 0 else "—"

    print(f"  Bets: {BOLD}{total_bets}{RESET}  W/L/P: {GREEN}{won}{RESET}/{RED}{lost}{RESET}/{YELLOW}{pending}{RESET}  "
          f"WR: {win_rate}   Staked: {staked:.1f}u   P&L: {pnl_colour(pnl)}   ROI: {pct_colour(roi)}")

    if by_sport:
        print(f"\n  By sport:")
        for s in by_sport:
            sp   = (s.get("sport") or "").upper()
            sb   = s.get("bets") or 0
            sw   = s.get("won") or 0
            spnl = float(s.get("pnl") or 0)
            sroi = float(s.get("roi_pct") or 0)
            print(f"    {sp:<8}  bets={sb}  won={sw}  pnl={pnl_colour(spnl)}  roi={pct_colour(sroi)}")

    if by_conf:
        print(f"\n  By confidence:")
        for conf in ["HIGH", "MEDIUM", "LOW"]:
            c = by_conf.get(conf)
            if not c:
                continue
            print(f"    {conf_badge(conf)} bets={c['bets']}  wr={c.get('win_rate','?')}%  "
                  f"pnl={pnl_colour(float(c.get('pnl',0)))}  roi={pct_colour(float(c.get('roi_pct',0)))}")


def show_model_stats(data: dict):
    if not data:
        print(f"  {RED}Model stats unavailable{RESET}")
        return

    latest = data.get("latest", [])
    print(section("MODEL PERFORMANCE"))

    if not latest:
        print(f"  {DIM}No model runs recorded yet{RESET}")
        return

    for m in latest:
        sport  = (m.get("sport") or "").upper()
        acc    = float(m.get("accuracy") or 0)
        auc    = float(m.get("roc_auc") or 0)
        cal    = float(m.get("calibration_score") or 0)
        n      = m.get("training_samples") or 0
        ran_at = str(m.get("ran_at") or "")[:16]

        auc_col = GREEN if auc >= 0.60 else (YELLOW if auc >= 0.55 else RED)
        print(f"  {BOLD}{sport:<8}{RESET} acc={acc:.3f}  auc={auc_col}{auc:.3f}{RESET}  "
              f"cal_err={cal:.4f}  samples={n}  {DIM}last trained {ran_at}{RESET}")


def show_recent_log(data: dict):
    if not data:
        print(f"  {RED}Trading log unavailable{RESET}")
        return

    logs = data.get("log", [])
    print(section(f"RECENT TRADING LOG  (last {len(logs[:20])})"))

    if not logs:
        print(f"  {DIM}No trading actions yet{RESET}")
        return

    for entry in logs[:20]:
        action = entry.get("action") or ""
        sport  = (entry.get("sport") or "").upper()
        sel    = (entry.get("selection") or "")[:20]
        odds   = entry.get("odds")
        stake  = entry.get("stake_units")
        status = entry.get("status") or ""
        ts     = str(entry.get("created_at") or "")[:16]

        details = entry.get("details") or {}
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except Exception:
                details = {}

        edge = details.get("edge")
        pnl  = details.get("pnl")

        if action == "PLACE":
            action_str = f"{GREEN}PLACE{RESET}"
            extra = f"edge={edge*100:+.1f}%" if edge is not None else ""
        elif action == "SETTLE_WON":
            action_str = f"{GREEN}WIN  {RESET}"
            extra = f"pnl={pnl_colour(float(pnl))}" if pnl is not None else ""
        elif action == "SETTLE_LOST":
            action_str = f"{RED}LOSS {RESET}"
            extra = f"pnl={pnl_colour(float(pnl))}" if pnl is not None else ""
        elif action == "FLAG_UNRESOLVED":
            action_str = f"{YELLOW}UNRESOLV{RESET}"
            extra = details.get("reason", "")[:30]
        else:
            action_str = f"{DIM}{action[:8]}{RESET}"
            extra = ""

        odds_str  = f"@{float(odds):.2f}" if odds else ""
        stake_str = f"{float(stake):.2f}u" if stake else ""

        print(f"  {DIM}{ts}{RESET}  {action_str}  {sport:<7} {sel:<20} "
              f"{odds_str:<7} {stake_str:<7} {extra}")


def show_todays_bets(data: dict):
    if not data:
        return

    bets = data.get("bets", [])
    print(section(f"TODAY'S VALUE BETS  ({len(bets)})"))

    if not bets:
        print(f"  {DIM}No value bets generated today (models may not have run yet){RESET}")
        return

    hdr = f"  {'Conf':<8} {'Sport':<8} {'Selection':<22} {'Edge':>7} {'Odds':>6} {'Stake':>7} {'Book'}"
    print(f"{DIM}{hdr}{RESET}")
    print(f"  {hr('·', 70)}")

    for b in bets[:10]:
        conf  = b.get("confidence") or "?"
        sport = (b.get("sport") or "").upper()[:6]
        sel   = (b.get("selection") or "")[:21]
        edge  = float(b.get("value_edge") or 0)
        odds  = float(b.get("best_odds") or 0)
        stake = float(b.get("recommended_stake_pct") or 0)
        book  = (b.get("bookmaker") or "")[:12]

        print(f"  {conf_badge(conf)} {sport:<8} {sel:<22} {edge*100:>6.1f}% {odds:>6.2f} {stake*100:>6.1f}% {DIM}{book}{RESET}")


# ── Main loop ──────────────────────────────────────────────────────────────────

def snapshot():
    health     = get("/health")
    healthy    = health is not None and health.get("status") == "ok"
    bankroll   = get("/paper/bankroll")
    open_bets  = get("/paper/open-bets")
    pnl        = get("/stats/pnl", {"days": 30})
    model      = get("/stats/model")
    log_data   = get("/paper/log", {"limit": 20})
    todays     = get("/bets/today")

    # Clear screen
    print("\033[H\033[J", end="")

    show_header(healthy)

    if not healthy:
        print(f"\n  {RED}Cannot reach API at {API_URL}{RESET}")
        print(f"  {DIM}Check: docker-compose up -d{RESET}\n")
        return

    show_bankroll(bankroll)
    print()
    show_todays_bets(todays)
    print()
    show_open_bets(open_bets)
    print()
    show_todays_pnl(pnl)
    print()
    show_model_stats(model)
    print()
    show_recent_log(log_data)
    print(f"\n{DIM}Refreshing every {args.interval}s — Ctrl+C to exit{RESET}")


def parse_args():
    p = argparse.ArgumentParser(description="Trading cycle monitor")
    p.add_argument("--interval", type=int, default=DEFAULT_INTERVAL,
                   help=f"Refresh interval in seconds (default: {DEFAULT_INTERVAL})")
    p.add_argument("--once", action="store_true",
                   help="Run a single snapshot then exit")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.once:
        snapshot()
        sys.exit(0)

    print(f"{CYAN}Starting trading monitor — polling {API_URL} every {args.interval}s{RESET}")
    while _running:
        snapshot()
        time.sleep(args.interval)
