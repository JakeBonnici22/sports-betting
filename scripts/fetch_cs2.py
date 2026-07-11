"""
Standalone CS2 historical data ingestion via PandaScore API.

Usage:
    docker compose run --rm api python /app/scripts/fetch_cs2.py

Requires PANDASCORE_API_KEY in .env (free tier at https://pandascore.co).
Fetches up to 5000 past CS2 matches and stores them in the matches table.
Once enough rows exist the CS2 model will train automatically on the next
trainer run, or manually via:
    docker compose run --rm trainer python /app/scripts/train_models.py
"""
import sys
import os
import asyncio
import aiohttp
import logging

sys.path.insert(0, "/app")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

from src.data.fetcher import fetch_cs2_pandascore_history, PANDASCORE_API_KEY


async def main():
    api_key = PANDASCORE_API_KEY or os.getenv("PANDASCORE_API_KEY", "")
    if not api_key:
        log.error("PANDASCORE_API_KEY is not set. Get a free key at https://pandascore.co")
        sys.exit(1)

    log.info("Starting CS2 PandaScore ingestion (up to 50 pages × 100 matches)…")
    async with aiohttp.ClientSession() as session:
        total = await fetch_cs2_pandascore_history(session, api_key, max_pages=50)
    log.info(f"Done — {total} CS2 matches stored.")


if __name__ == "__main__":
    asyncio.run(main())
