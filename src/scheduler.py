"""
Scheduler: runs daily pipeline via APScheduler.
  05:00 - Fetch latest odds + match data
  05:30 - Retrain models on fresh data
  06:00 - Run prediction + value detection pipeline
  18:00 - Evening odds refresh + re-predict for next-day matches
  Real-time: settle completed bets every 20 minutes
"""

import os
import logging
import asyncio
import subprocess
import sys
from datetime import datetime
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("/app/logs/scheduler.log"),
    ],
)
log = logging.getLogger("scheduler")

sys.path.insert(0, "/app")


def run_step(name: str, fn):
    """Run a pipeline step with error handling."""
    log.info(f"▶ Starting: {name}")
    try:
        fn()
        log.info(f"✓ Complete: {name}")
    except Exception as e:
        log.error(f"✗ Failed: {name} — {e}", exc_info=True)


def fetch_data():
    import asyncio
    from src.data.fetcher import run_fetch
    asyncio.run(run_fetch())


def train_models():
    from src.models.trainer import train_all
    train_all()


def run_predictions():
    from src.strategy.value_engine import run_predictions as predict
    predict()


def auto_place_bets():
    """Auto-place paper bets (and live bets if enabled) for all qualifying predictions."""
    from src.execution.paper_trader import run_auto_place, get_pending_predictions
    run_auto_place()
    # Live trading runs after paper — only for APPROVED markets
    if os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true":
        from src.execution.live_trader import run_live_auto_place
        predictions = get_pending_predictions()
        run_live_auto_place(predictions)


def settle_bets():
    """Auto-settle paper bets for completed matches."""
    # First pull exchange results so Betfair stub matches are marked finished.
    try:
        from src.data.fetcher import settle_betfair_results
        settle_betfair_results()
    except Exception as e:
        log.warning(f"Betfair result settlement step failed (non-fatal): {e}")
    from src.execution.paper_trader import run_auto_settle
    run_auto_settle()
    # Settle live bets too
    if os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true":
        from src.execution.live_trader import run_live_auto_settle
        run_live_auto_settle()


def start_trading():
    """Start the exchange trading session (non-blocking — runs in background thread)."""
    from src.trading.trader import run_trading_session, TRADE_ENABLED
    if not TRADE_ENABLED:
        log.info("TRADE_ENABLED=false — skipping trading session")
        return
    run_trading_session(duration_minutes=180)


def closing_snapshot():
    """Capture a near-close odds snapshot for imminent matches (starting within ~1h)
    so CLV is measured against a genuine closing line, not the coarse 3x/day fetch.
    Runs every 15 min; near match time markets are most liquid, so this is the best
    proxy for the true close available without a live stream."""
    try:
        from src.data.fetcher import fetch_betfair_odds
        n = fetch_betfair_odds(hours_ahead=1)
        log.info(f"Closing snapshot: {n} odds captured for imminent matches")
    except Exception as e:
        log.warning(f"Closing snapshot failed (non-fatal): {e}")


def betfair_keep_alive():
    """Refresh Betfair session to prevent expiry (sessions last ~12h)."""
    if os.getenv("LIVE_TRADING_ENABLED", "false").lower() != "true":
        return
    try:
        from src.execution.betfair_client import get_client
        client = get_client()
        client._ensure_session()
        log.info("Betfair: session keep-alive OK")
    except Exception as e:
        log.error(f"Betfair keep-alive failed: {e}")


def morning_pipeline():
    """Full morning pipeline: fetch → train → predict."""
    log.info("=== MORNING PIPELINE STARTING ===")
    run_step("Fetch odds & match data", fetch_data)
    run_step("Train models", train_models)
    run_step("Generate predictions", run_predictions)
    log.info("=== MORNING PIPELINE COMPLETE ===")


def evening_refresh():
    """Evening refresh: update odds + regenerate predictions."""
    log.info("=== EVENING REFRESH STARTING ===")
    run_step("Fetch evening odds", fetch_data)
    run_step("Generate evening predictions", run_predictions)
    log.info("=== EVENING REFRESH COMPLETE ===")



def midday_refresh():
    """Midday refresh: fetch updated odds + place bets on matches 24-72h out before lines sharpen."""
    log.info("=== MIDDAY REFRESH STARTING ===")
    run_step("Fetch midday odds", fetch_data)
    run_step("Generate midday predictions", run_predictions)
    run_step("Place early bets (24-72h window)", auto_place_bets)
    log.info("=== MIDDAY REFRESH COMPLETE ===")

def main():
    scheduler = BlockingScheduler(timezone="UTC")

    # Morning full pipeline: 05:00 UTC daily
    scheduler.add_job(
        morning_pipeline,
        CronTrigger(hour=5, minute=0),
        id="morning_pipeline",
        name="Morning: Fetch + Train + Predict",
        misfire_grace_time=600,
    )

    # Auto-place paper bets right after predictions: 06:15 UTC
    scheduler.add_job(
        auto_place_bets,
        CronTrigger(hour=6, minute=15),
        id="auto_place_morning",
        name="Auto-place paper bets (morning)",
        misfire_grace_time=300,
    )

    # Evening odds refresh: 17:00 UTC daily
    scheduler.add_job(
        evening_refresh,
        CronTrigger(hour=17, minute=0),
        id="evening_refresh",
        name="Evening: Refresh + Predict",
        misfire_grace_time=600,
    )

    # Auto-place after evening refresh: 17:30 UTC
    scheduler.add_job(
        auto_place_bets,
        CronTrigger(hour=17, minute=30),
        id="auto_place_evening",
        name="Auto-place paper bets (evening)",
        misfire_grace_time=300,
    )

    # Midday refresh: catch matches 24-72h out while lines are still soft
    scheduler.add_job(
        midday_refresh,
        CronTrigger(hour=11, minute=0),
        id="midday_refresh",
        name="Midday: Refresh + place early bets",
        misfire_grace_time=300,
    )

    # Settle bets every hour
    scheduler.add_job(
        settle_bets,
        "interval",
        minutes=20,
        id="settle_bets",
        name="Auto-settle completed bets",
    )

    # Closing-line snapshot every 15 min: re-fetch odds for matches starting within
    # ~1h so CLV is measured against a genuine near-close price (fixes CLV=0 artifacts
    # from only fetching odds 3x/day).
    scheduler.add_job(
        closing_snapshot,
        "interval",
        minutes=15,
        id="closing_snapshot",
        name="Closing-line odds snapshot",
    )

    # Betfair session keep-alive every 6 hours (sessions expire ~12h)
    scheduler.add_job(
        betfair_keep_alive,
        "interval",
        hours=6,
        id="betfair_keep_alive",
        name="Betfair session keep-alive",
    )

    # Exchange trading sessions (pre-match windows, 3h each)
    # 09:00 UTC — European morning markets (soccer/tennis kick-offs 11:00-14:00)
    scheduler.add_job(
        start_trading,
        CronTrigger(hour=9, minute=0),
        id="trading_morning",
        name="Exchange trading: morning session",
        misfire_grace_time=300,
    )
    # 13:00 UTC — Afternoon markets
    scheduler.add_job(
        start_trading,
        CronTrigger(hour=13, minute=0),
        id="trading_afternoon",
        name="Exchange trading: afternoon session",
        misfire_grace_time=300,
    )

    log.info("Scheduler started. Jobs registered:")
    for job in scheduler.get_jobs():
        log.info(f"  • {job.name}")

    # Run morning pipeline immediately on startup if models don't exist
    import os
    from pathlib import Path
    if not Path("/app/data/models/soccer_latest.pkl").exists():
        log.info("No models found — running initial pipeline now...")
        morning_pipeline()

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped")


if __name__ == "__main__":
    main()
