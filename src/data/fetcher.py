"""
Data fetcher: pulls from The Odds API (odds) + Football-Data.org (soccer stats)
+ Open Tennis data for tennis. All free tier compatible.
"""

import os
import logging
import asyncio
import aiohttp
import json
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Optional
import psycopg2
from psycopg2.extras import execute_values
import time

# Retry config
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2  # seconds — doubles each attempt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
FOOTBALL_API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "")

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
FOOTBALL_API_BASE = "https://api.football-data.org/v4"
PANDASCORE_API_BASE = "https://api.pandascore.co"
PANDASCORE_API_KEY = os.getenv("PANDASCORE_API_KEY", "")
DATAGOLF_API_KEY   = os.getenv("DATAGOLF_API_KEY", "")
DATAGOLF_BASE      = "https://feeds.datagolf.com"

# Cricsheet JSON downloads. Men's internationals + the franchise/women's leagues
# that actually appear on Betfair (MLC, IPL, BBL, PSL, CPL, SA20, T20 Blast, The
# Hundred, LPL, BPL, women's internationals + WBBL/WPL). Verified to return HTTP 200.
CRICSHEET_T20_URL  = "https://cricsheet.org/downloads/t20s_male_json.zip"
CRICSHEET_ODI_URL  = "https://cricsheet.org/downloads/odis_male_json.zip"
_CRICSHEET = "https://cricsheet.org/downloads/{}_json.zip"
CRICSHEET_LEAGUE_URLS = {
    code: _CRICSHEET.format(code) for code in [
        "t20s_male", "odis_male",            # men's internationals
        "t20s_female", "odis_female",        # women's internationals
        "mlc",                               # Major League Cricket (USA)
        "ipl", "bbl", "psl", "cpl", "sat",   # top franchise T20
        "ntb", "hnd", "lpl", "bpl",          # T20 Blast, The Hundred, LPL, BPL
        "wbb", "wpl",                        # women's franchise (WBBL, WPL)
    ]
}
# Refreshed every incremental fetch (in/around season around mid-year); the rest
# are picked up by the one-time bulk load and stay fresh via ON CONFLICT upserts.
CRICSHEET_INCREMENTAL = ["t20s_male", "odis_male", "t20s_female", "odis_female", "mlc"]
HISTORY_MIN_CRICKET = 300

# Football-Data.org league IDs for historical results (recent, API-keyed)
FOOTBALL_DATA_LEAGUES = {
    "soccer_epl":               2021,
    "soccer_spain_la_liga":     2014,
    "soccer_germany_bundesliga":2002,
    "soccer_italy_serie_a":     2019,
    "soccer_france_ligue_one":  2015,
    "soccer_uefa_champs_league":2001,
}

# football-data.co.uk bulk CSV — free, no API key, ~380 matches/season
FDUK_BASE = "https://www.football-data.co.uk/mmz4281"
FDUK_DIVS = {
    "E0":  "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1":  "soccer_germany_bundesliga",
    "I1":  "soccer_italy_serie_a",
    "F1":  "soccer_france_ligue_one",
    # Tier 2 — more data, more bet opportunities
    "E1":  "soccer_championship",
    "N1":  "soccer_netherlands_eredivisie",
    "P1":  "soccer_portugal_primeira_liga",
    "B1":  "soccer_belgium_first_division_a",
    "SC0": "soccer_scotland_premiership",
    "SP2": "soccer_spain_segunda_division",  # ~462 games/season, good Pinnacle coverage
    "F2":  "soccer_france_ligue_deux",       # ~380 games/season
    # Tier 3 — additional volume
    "D2":  "soccer_germany_bundesliga2",   # ~306 games/season, Pinnacle covered
    "T1":  "soccer_turkey_super_lig",      # ~306 games/season
    "G1":  "soccer_greece_super_league",   # ~240 games/season
    "E2":  "soccer_england_league_one",    # ~552 games/season
    "I2":  "soccer_italy_serie_b",         # ~380 games/season
}
FDUK_BULK_START_YEAR = 2010   # fetch from 2010/11 season onwards

# Jeff Sackmann ATP + WTA datasets — free, GitHub
ATP_DATA_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"
WTA_DATA_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master"
ATP_BULK_START_YEAR = 2010

# Thresholds below which we trigger a bulk historical load
HISTORY_MIN_SOCCER = 5_000
HISTORY_MIN_TENNIS = 5_000

# Sports config for The Odds API
SPORTS_CONFIG = {
    "soccer": [
        # European — in-season Oct–May
        "soccer_epl",
        "soccer_spain_la_liga",
        "soccer_germany_bundesliga",
        "soccer_italy_serie_a",
        "soccer_france_ligue_one",
        "soccer_uefa_champs_league",
        "soccer_uefa_europa_league",
        "soccer_uefa_europa_conference_league",
        "soccer_efl_champ",
        "soccer_netherlands_eredivisie",
        "soccer_portugal_primeira_liga",
        "soccer_belgium_first_div",
        "soccer_spl",                        # Scotland (was: soccer_scotland_premiership)
        "soccer_germany_bundesliga2",
        "soccer_turkey_super_league",         # Turkey (was: soccer_turkey_super_lig)
        "soccer_greece_super_league",
        "soccer_england_league1",             # League 1 (was: soccer_england_league_one)
        "soccer_italy_serie_b",
        "soccer_spain_segunda_division",
        # Year-round / summer leagues
        "soccer_usa_mls",
        "soccer_brazil_campeonato",
        "soccer_argentina_primera_division",
        "soccer_conmebol_copa_libertadores",
        "soccer_conmebol_copa_sudamericana",
        "soccer_norway_eliteserien",
        "soccer_sweden_allsvenskan",
        "soccer_denmark_superliga",
        "soccer_saudi_arabia_pro_league",
        "soccer_japan_j_league",
        "soccer_mexico_ligamx",
        "soccer_brazil_serie_b",
        "soccer_chile_campeonato",
        "soccer_china_superleague",
        "soccer_finland_veikkausliiga",
        "soccer_league_of_ireland",
        "soccer_sweden_superettan",
        "soccer_fifa_world_cup",          # FIFA World Cup 2026 (Jun-Jul)
    ],
    # Tennis: Grand Slams as fallback — active events discovered dynamically
    "tennis": [
        "tennis_atp_french_open",
        "tennis_wta_french_open",
        "tennis_atp_wimbledon",
        "tennis_wta_wimbledon",
        "tennis_atp_us_open",
        "tennis_wta_us_open",
        "tennis_atp_australian_open",
        "tennis_wta_australian_open",
        "tennis_atp_abu_dhabi",
        "tennis_wta_abu_dhabi",
    ],
    # Cricket: major formats available on Odds API
    "cricket": [
        "cricket_ipl",
        "cricket_big_bash",
        "cricket_caribbean_premier_league",
        "cricket_sa20",
        "cricket_international_t20",
        "cricket_odi",
        "cricket_test_match",
    ],
    # Golf: H2H matchup markets (available at major events)
    "golf": [
        "golf_masters_tournament_winner",
        "golf_us_open_winner",
        "golf_the_open_championship_winner",
        "golf_pga_championship_winner",
        "golf_players_championship",
        "golf_us_open",
    ],
}

# Key bookmakers to track (focus on sharp books)
TARGET_BOOKMAKERS = [
    "pinnacle", "betfair_ex_eu", "matchbook",
    "draftkings", "fanduel", "betway", "unibet_eu",
    "bet365", "williamhill", "paddypower"
]


def get_db():
    return psycopg2.connect(DB_URL)


async def fetch_odds(session: aiohttp.ClientSession, sport_key: str,
                     extra_markets: str = "") -> list:
    """Fetch upcoming odds from The Odds API with exponential backoff retry."""
    if not ODDS_API_KEY:
        log.warning("No ODDS_API_KEY set — skipping live odds fetch")
        return []

    markets = "h2h,totals"
    if extra_markets:
        markets += f",{extra_markets}"

    url = f"{ODDS_API_BASE}/sports/{sport_key}/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "eu,uk,us,au",
        "markets": markets,
        "oddsFormat": "decimal",
        "dateFormat": "iso",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    log.info(f"Fetched {len(data)} events for {sport_key}")
                    return data
                elif resp.status == 401:
                    try:
                        body = await resp.json()
                        if body.get("error_code") == "OUT_OF_USAGE_CREDITS":
                            log.error("Odds API: Monthly usage quota exhausted — get a new API key or wait for monthly reset")
                        else:
                            log.error(f"Odds API: Auth failed ({body.get('message', 'unknown')}) — check ODDS_API_KEY")
                    except Exception:
                        log.error("Odds API: 401 Unauthorized — check API key or quota at the-odds-api.com")
                    return []
                elif resp.status == 422:
                    if extra_markets and params["markets"] != "h2h,totals":
                        log.warning(f"Odds API: {sport_key} 422 with extra markets — retrying with h2h,totals only")
                        params["markets"] = "h2h,totals"
                        continue
                    log.warning(f"Odds API: sport {sport_key} not available — not retrying")
                    return []
                elif resp.status == 429:
                    wait = 60
                    log.warning(f"Odds API: Rate limit hit, sleeping {wait}s before retry {attempt}/{MAX_RETRIES}")
                    await asyncio.sleep(wait)
                else:
                    wait = RETRY_BACKOFF_BASE ** attempt
                    log.warning(f"Odds API {resp.status} for {sport_key}, retry {attempt}/{MAX_RETRIES} in {wait}s")
                    await asyncio.sleep(wait)
        except asyncio.TimeoutError:
            wait = RETRY_BACKOFF_BASE ** attempt
            log.warning(f"Odds API timeout for {sport_key}, retry {attempt}/{MAX_RETRIES} in {wait}s")
            await asyncio.sleep(wait)
        except Exception as e:
            wait = RETRY_BACKOFF_BASE ** attempt
            log.error(f"Error fetching odds for {sport_key} (attempt {attempt}): {e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(wait)

    log.error(f"All {MAX_RETRIES} attempts failed for {sport_key}")
    return []


async def fetch_soccer_stats(session: aiohttp.ClientSession, league_id: int) -> dict:
    """Fetch soccer match stats from Football-Data.org with retry."""
    if not FOOTBALL_API_KEY:
        return {}

    url = f"{FOOTBALL_API_BASE}/competitions/{league_id}/matches"
    headers = {"X-Auth-Token": FOOTBALL_API_KEY}
    params = {"status": "FINISHED", "limit": 100}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            async with session.get(url, headers=headers, params=params, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 200:
                    return await resp.json()
                elif resp.status == 429:
                    wait = 60
                    log.warning(f"Football API rate limited, sleeping {wait}s (attempt {attempt}/{MAX_RETRIES})")
                    await asyncio.sleep(wait)
                else:
                    wait = RETRY_BACKOFF_BASE ** attempt
                    log.warning(f"Football API status {resp.status} for league {league_id}, retry {attempt}/{MAX_RETRIES} in {wait}s")
                    await asyncio.sleep(wait)
        except asyncio.TimeoutError:
            wait = RETRY_BACKOFF_BASE ** attempt
            log.warning(f"Football API timeout for league {league_id}, retry {attempt}/{MAX_RETRIES} in {wait}s")
            await asyncio.sleep(wait)
        except Exception as e:
            wait = RETRY_BACKOFF_BASE ** attempt
            log.error(f"Error fetching soccer stats for league {league_id} (attempt {attempt}): {e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(wait)

    log.error(f"All {MAX_RETRIES} attempts failed for soccer league {league_id}")
    return {}


def store_soccer_history(data: dict, league_name: str):
    """Parse Football-Data.org response and store finished matches."""
    matches = data.get("matches", [])
    if not matches:
        return

    conn = get_db()
    cur = conn.cursor()

    stored = 0
    for m in matches:
        try:
            status = m.get("status", "")
            if status != "FINISHED":
                continue

            match_id = f"fd_{m['id']}"
            home = m["homeTeam"]["name"]
            away = m["awayTeam"]["name"]
            score = m.get("score", {})
            ft = score.get("fullTime", {})
            home_score = ft.get("home")
            away_score = ft.get("away")
            match_date = m.get("utcDate")

            if home_score is None or away_score is None:
                continue

            if home_score > away_score:
                winner = home
            elif away_score > home_score:
                winner = away
            else:
                winner = "draw"

            cur.execute("""
                INSERT INTO matches (sport, match_id, home_team, away_team, league,
                                     match_date, status, home_score, away_score, winner)
                VALUES (%s, %s, %s, %s, %s, %s, 'finished', %s, %s, %s)
                ON CONFLICT (match_id) DO NOTHING
            """, ("soccer", match_id, home, away, league_name, match_date,
                  home_score, away_score, winner))
            stored += 1
        except Exception:
            continue

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"Stored {stored} historical soccer matches for {league_name}")


def _has_sufficient_history() -> bool:
    """Return True if DB already has enough historical data for training."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM matches WHERE sport='soccer' AND status='finished'")
    soccer = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM matches WHERE sport='tennis' AND status='finished'")
    tennis = cur.fetchone()[0]
    cur.close()
    conn.close()
    return soccer >= HISTORY_MIN_SOCCER and tennis >= HISTORY_MIN_TENNIS


def _fduk_season_codes(start_year: int) -> list[str]:
    """Generate football-data.co.uk season codes, e.g. 2010 → '1011'."""
    current_year = datetime.now().year
    # Don't include the current ongoing season
    return [
        f"{str(y)[2:]}{str(y + 1)[2:]}"
        for y in range(start_year, current_year - 1)
    ]


def _store_fduk_csv(csv_text: str, league_name: str, div_code: str, season: str) -> int:
    """Parse a football-data.co.uk CSV and upsert into matches table."""
    import io, csv as csvmod

    conn = get_db()
    cur = conn.cursor()
    stored = 0

    try:
        reader = csvmod.DictReader(io.StringIO(csv_text))
        for row in reader:
            try:
                date_str = row.get("Date", "").strip()
                if not date_str:
                    continue
                match_date = None
                for fmt in ("%d/%m/%y", "%d/%m/%Y"):
                    try:
                        match_date = datetime.strptime(date_str, fmt)
                        break
                    except ValueError:
                        pass
                if match_date is None:
                    continue

                home = row.get("HomeTeam", "").strip()
                away = row.get("AwayTeam", "").strip()
                if not home or not away:
                    continue

                fthg = row.get("FTHG", "").strip()
                ftag = row.get("FTAG", "").strip()
                if not fthg or not ftag:
                    continue

                home_score, away_score = int(fthg), int(ftag)
                winner = home if home_score > away_score else (away if away_score > home_score else "draw")
                match_id = f"fduk_{div_code}_{season}_{home[:10]}_{away[:10]}_{date_str.replace('/', '')}"

                def _int_col(key):
                    v = row.get(key, "").strip()
                    return int(v) if v.isdigit() else None

                home_sot     = _int_col("HST")
                away_sot     = _int_col("AST")
                home_shots   = _int_col("HS")
                away_shots   = _int_col("AS")
                home_corners = _int_col("HC")
                away_corners = _int_col("AC")
                home_yellows = _int_col("HY")
                away_yellows = _int_col("AY")
                home_reds    = _int_col("HR")
                away_reds    = _int_col("AR")

                cur.execute("""
                    INSERT INTO matches (sport, match_id, home_team, away_team, league,
                                         match_date, status, home_score, away_score, winner,
                                         home_shots_on_target, away_shots_on_target,
                                         home_shots, away_shots, home_corners, away_corners,
                                         home_yellows, away_yellows, home_reds, away_reds)
                    VALUES (%s, %s, %s, %s, %s, %s, 'finished', %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (match_id) DO UPDATE SET
                        home_shots_on_target = COALESCE(EXCLUDED.home_shots_on_target,
                                                        matches.home_shots_on_target),
                        away_shots_on_target = COALESCE(EXCLUDED.away_shots_on_target,
                                                        matches.away_shots_on_target),
                        home_shots   = COALESCE(EXCLUDED.home_shots,   matches.home_shots),
                        away_shots   = COALESCE(EXCLUDED.away_shots,   matches.away_shots),
                        home_corners = COALESCE(EXCLUDED.home_corners, matches.home_corners),
                        away_corners = COALESCE(EXCLUDED.away_corners, matches.away_corners),
                        home_yellows = COALESCE(EXCLUDED.home_yellows, matches.home_yellows),
                        away_yellows = COALESCE(EXCLUDED.away_yellows, matches.away_yellows),
                        home_reds    = COALESCE(EXCLUDED.home_reds,    matches.home_reds),
                        away_reds    = COALESCE(EXCLUDED.away_reds,    matches.away_reds)
                """, ("soccer", match_id, home, away, league_name,
                      match_date, home_score, away_score, winner, home_sot, away_sot,
                      home_shots, away_shots, home_corners, away_corners,
                      home_yellows, away_yellows, home_reds, away_reds))
                stored += 1
            except Exception as e:
                log.debug(f"FDUK row parse error: {e} | row={dict(list(row.items())[:5])}")
                continue
        conn.commit()
    finally:
        cur.close()
        conn.close()

    return stored


async def fetch_soccer_bulk_history(session: aiohttp.ClientSession) -> int:
    """
    Bulk-load soccer history from football-data.co.uk CSV files.
    Covers 5 top European leagues from FDUK_BULK_START_YEAR to last completed season.
    No API key required.
    """
    seasons = _fduk_season_codes(FDUK_BULK_START_YEAR)
    total = 0
    log.info(f"FDUK bulk fetch: {len(seasons)} seasons × {len(FDUK_DIVS)} leagues")

    for season in seasons:
        for div_code, league_name in FDUK_DIVS.items():
            url = f"{FDUK_BASE}/{season}/{div_code}.csv"
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 200:
                        text = await resp.text(encoding="latin-1")
                        n = _store_fduk_csv(text, league_name, div_code, season)
                        total += n
                    elif resp.status != 404:
                        log.warning(f"FDUK {div_code}/{season}: HTTP {resp.status}")
                await asyncio.sleep(0.15)  # be polite
            except Exception as e:
                log.warning(f"FDUK {div_code}/{season} error: {e}")

    log.info(f"FDUK bulk fetch complete: {total} matches stored")
    return total


async def fetch_historical_tennis(session: aiohttp.ClientSession,
                                   start_year: int = None) -> list:
    """
    Fetch ATP match data from Jeff Sackmann's public GitHub repo.
    start_year defaults to ATP_BULK_START_YEAR for initial bulk load,
    or current_year-1 for daily incremental updates.
    """
    current_year = datetime.now().year
    if start_year is None:
        start_year = current_year - 1  # incremental: just last + current year

    years = list(range(start_year, current_year + 1))
    matches = []

    for year in years:
        url = f"{ATP_DATA_BASE}/atp_matches_{year}.csv"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    import io, csv as _csv
                    text = await resp.text()
                    reader = _csv.DictReader(io.StringIO(text))
                    year_matches = [row for row in reader if row.get("winner_name")]
                    matches.extend(year_matches)
                    log.info(f"ATP {year}: fetched {len(year_matches)} matches")
                elif resp.status != 404:
                    log.warning(f"ATP {year}: HTTP {resp.status}")
        except Exception as e:
            log.error(f"Error fetching ATP data for {year}: {e}")

    # Challenger + qualifying matches — 3-4x more volume, historically higher edge
    for year in years:
        url = f"{ATP_DATA_BASE}/atp_matches_qual_chall_{year}.csv"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    import io, csv as _csv
                    text = await resp.text()
                    reader = _csv.DictReader(io.StringIO(text))
                    chall_matches = [row for row in reader if row.get("winner_name")]
                    matches.extend(chall_matches)
                    log.info(f"ATP Challenger {year}: fetched {len(chall_matches)} matches")
                elif resp.status == 404:
                    pass  # file may not exist for some years
                else:
                    log.warning(f"ATP Challenger {year}: HTTP {resp.status}")
        except Exception as e:
            log.error(f"Error fetching ATP Challenger data for {year}: {e}")

    return matches


def upsert_match(cur, sport: str, match_data: dict):
    """Insert or update a match record."""
    if sport == "tennis":
        cur.execute("""
            INSERT INTO matches (sport, match_id, player1, player2, league, match_date, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (match_id) DO UPDATE SET
                status = EXCLUDED.status,
                league = EXCLUDED.league,
                winner = matches.winner
        """, (
            "tennis",
            match_data["match_id"],
            match_data.get("player1"),
            match_data.get("player2"),
            match_data.get("league", "Hard"),
            match_data.get("match_date"),
            match_data.get("status", "upcoming"),
        ))
    else:
        cur.execute("""
            INSERT INTO matches (sport, match_id, home_team, away_team, league, match_date, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (match_id) DO UPDATE SET
                status = EXCLUDED.status,
                home_score = EXCLUDED.home_score,
                away_score = EXCLUDED.away_score,
                winner = EXCLUDED.winner
        """, (
            "soccer",
            match_data["match_id"],
            match_data.get("home_team"),
            match_data.get("away_team"),
            match_data.get("league"),
            match_data.get("match_date"),
            match_data.get("status", "upcoming"),
        ))


async def fetch_scores(session: aiohttp.ClientSession, sport_key: str, sport: str, days_from: int = 3) -> int:
    """
    Fetch recently completed event scores from Odds API and update match records.
    Uses the same UUID match_ids as the odds events, enabling bet settlement.
    """
    if not ODDS_API_KEY:
        return 0

    url = f"{ODDS_API_BASE}/sports/{sport_key}/scores"
    params = {"apiKey": ODDS_API_KEY, "daysFrom": days_from}

    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=20)) as resp:
            if resp.status != 200:
                return 0
            events = await resp.json()
    except Exception as e:
        log.warning(f"Scores fetch failed for {sport_key}: {e}")
        return 0

    if not events:
        return 0

    conn = get_db()
    cur = conn.cursor()
    updated = 0

    for event in events:
        if not event.get("completed"):
            continue

        match_id = event.get("id", "")
        scores = event.get("scores") or []
        home_team = event.get("home_team", "")
        away_team = event.get("away_team", "")

        if sport == "soccer" and len(scores) >= 2:
            try:
                home_score = int(scores[0]["score"])
                away_score = int(scores[1]["score"])
                winner = home_team if home_score > away_score else (away_team if away_score > home_score else "draw")
                cur.execute("""
                    UPDATE matches
                    SET status = 'finished', home_score = %s, away_score = %s, winner = %s
                    WHERE match_id = %s AND status != 'finished'
                """, (home_score, away_score, winner, match_id))
                if cur.rowcount:
                    updated += 1
            except (ValueError, KeyError):
                pass

        elif sport == "tennis":
            # Odds API tennis scores: scores[0] is winner (most sets won)
            # Determine winner from scores if available, else from home_team (default)
            winner = None
            if len(scores) >= 2:
                try:
                    p1_sets = int(scores[0]["score"])
                    p2_sets = int(scores[1]["score"])
                    winner = scores[0]["name"] if p1_sets > p2_sets else scores[1]["name"]
                except (ValueError, KeyError, IndexError):
                    winner = home_team  # fallback: home_team is player1 in Odds API
            else:
                winner = home_team

            if winner:
                cur.execute("""
                    UPDATE matches
                    SET status = 'finished', winner = %s, player1 = %s, player2 = %s
                    WHERE match_id = %s AND status != 'finished'
                """, (winner, home_team, away_team, match_id))
                if cur.rowcount:
                    updated += 1

        elif sport in ("cricket", "golf"):
            # H2H markets — Odds API provides scores as [{"name": winner_name, "score": "1"}]
            # Winner is the team/player with the higher score or marked as completed winner
            winner = None
            if len(scores) >= 2:
                try:
                    s0 = int(scores[0]["score"])
                    s1 = int(scores[1]["score"])
                    winner = scores[0]["name"] if s0 > s1 else scores[1]["name"]
                except (ValueError, KeyError, IndexError):
                    winner = home_team  # fallback
            elif len(scores) == 1:
                winner = scores[0]["name"]
            else:
                winner = home_team  # completed with no score detail — assume home won
            if winner:
                cur.execute("""
                    UPDATE matches
                    SET status = 'finished', winner = %s, home_team = %s, away_team = %s
                    WHERE match_id = %s AND status != 'finished'
                """, (winner, home_team, away_team, match_id))
                if cur.rowcount:
                    updated += 1

    # Soccer cross-ID sync: update Odds API UUID matches using Football-Data.org results
    # that share same home_team + away_team + date but different match_id prefix
    if sport == "soccer":
        cur.execute("""
            UPDATE matches AS t
            SET status     = 'finished',
                home_score = s.home_score,
                away_score = s.away_score,
                winner     = s.winner
            FROM matches AS s
            WHERE t.sport  = 'soccer'
              AND t.status  = 'upcoming'
              AND s.sport   = 'soccer'
              AND s.status  = 'finished'
              AND s.home_score IS NOT NULL
              AND t.home_team = s.home_team
              AND t.away_team = s.away_team
              AND DATE(t.match_date AT TIME ZONE 'UTC') = DATE(s.match_date AT TIME ZONE 'UTC')
              AND t.match_id != s.match_id
        """)
        cross_updated = cur.rowcount
        if cross_updated:
            log.info(f"Cross-ID soccer sync: updated {cross_updated} matches from results")
            updated += cross_updated

    conn.commit()
    cur.close()
    conn.close()

    if updated:
        log.info(f"Scores update: marked {updated} {sport} matches as finished ({sport_key})")
    return updated


# ── ESPN unofficial scoreboard API (no key, broad league coverage) ─────────────

ESPN_API_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"

# Maps our Odds API sport_key → ESPN league slug.
# Excludes leagues already covered by football-data.org (EPL, La Liga, etc.)
ESPN_LEAGUE_SLUGS: dict[str, str] = {
    "soccer_efl_champ":                   "eng.2",
    "soccer_england_league1":             "eng.3",
    "soccer_spl":                         "sco.1",
    "soccer_belgium_first_div":           "bel.1",
    "soccer_turkey_super_league":         "tur.1",
    "soccer_greece_super_league":         "gre.1",
    "soccer_italy_serie_b":               "ita.2",
    "soccer_spain_segunda_division":      "esp.2",
    "soccer_usa_mls":                     "usa.1",
    "soccer_brazil_campeonato":           "bra.1",
    "soccer_argentina_primera_division":  "arg.1",
    "soccer_conmebol_copa_libertadores":  "conmebol.libertadores",
    "soccer_conmebol_copa_sudamericana":  "conmebol.sudamericana",
    "soccer_norway_eliteserien":          "nor.1",
    "soccer_sweden_allsvenskan":          "swe.1",
    "soccer_denmark_superliga":           "den.superliga",
    "soccer_saudi_arabia_pro_league":     "sau.1",
    "soccer_japan_j_league":              "jpn.1",
    "soccer_mexico_ligamx":               "mex.1",
    "soccer_uefa_europa_league":          "uefa.europa",
    "soccer_uefa_europa_conference_league": "uefa.europa.conf",
}


def _espn_team_similarity(espn_name: str, db_name: str) -> float:
    """Fuzzy similarity between ESPN team name and DB team name, 0–1."""
    a, b = espn_name.lower().strip(), db_name.lower().strip()
    if a == b:
        return 1.0
    # One is substring of the other (e.g. "Huesca" ↔ "SD Huesca")
    if a in b or b in a:
        return 0.9
    return SequenceMatcher(None, a, b).ratio()


def _update_espn_match(home_espn: str, away_espn: str,
                       home_score: int, away_score: int,
                       sport_key: str, event_date: datetime, conn) -> bool:
    """Find the closest DB row for an ESPN result and mark it finished. Returns True if updated."""
    from psycopg2.extras import RealDictCursor
    cur = conn.cursor(cursor_factory=RealDictCursor)
    cur.execute("""
        SELECT match_id, home_team, away_team FROM matches
        WHERE sport = 'soccer'
          AND status = 'upcoming'
          AND match_date BETWEEN %s - INTERVAL '1 day' AND %s + INTERVAL '1 day'
    """, (event_date, event_date))
    rows = cur.fetchall()
    cur.close()

    if not rows:
        return False

    best_id, best_score = None, 0.0
    best_home_db = best_away_db = ""
    for row in rows:
        sim_h = _espn_team_similarity(home_espn, row["home_team"] or "")
        sim_a = _espn_team_similarity(away_espn, row["away_team"] or "")
        combined = sim_h + sim_a
        if combined > best_score:
            best_score = combined
            best_id = row["match_id"]
            best_home_db = row["home_team"] or home_espn
            best_away_db = row["away_team"] or away_espn

    if best_score < 1.2:  # require at least ~0.6 per team on average
        log.debug(f"ESPN: no confident DB match for {home_espn} vs {away_espn} "
                  f"in {sport_key} (best sim={best_score:.2f})")
        return False

    winner = best_home_db if home_score > away_score else (
        best_away_db if away_score > home_score else "draw"
    )
    cur = conn.cursor()
    cur.execute("""
        UPDATE matches
        SET status = 'finished', home_score = %s, away_score = %s, winner = %s
        WHERE match_id = %s AND status = 'upcoming'
    """, (home_score, away_score, winner, best_id))
    updated = cur.rowcount
    cur.close()

    if updated:
        log.info(f"ESPN results: {sport_key} | {best_home_db} {home_score}–{away_score} {best_away_db}")
    return bool(updated)


async def fetch_results_espn(session: aiohttp.ClientSession,
                              sport_key: str, conn, days_back: int = 3) -> int:
    """
    Fetch completed results from ESPN scoreboard API (no API key required).
    Covers leagues not available via football-data.org or when Odds API quota is exhausted.
    """
    slug = ESPN_LEAGUE_SLUGS.get(sport_key)
    if not slug:
        return 0

    total_updated = 0
    for d in range(days_back + 1):
        date_str = (datetime.utcnow() - timedelta(days=d)).strftime("%Y%m%d")
        url = f"{ESPN_API_BASE}/{slug}/scoreboard"
        try:
            async with session.get(url, params={"dates": date_str},
                                   timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    log.debug(f"ESPN {slug} {date_str}: HTTP {resp.status}")
                    continue
                data = await resp.json()
        except Exception as e:
            log.warning(f"ESPN fetch failed for {slug} {date_str}: {e}")
            continue

        for event in data.get("events", []):
            try:
                status_type = event.get("status", {}).get("type", {})
                if not status_type.get("completed"):
                    continue

                competitions = event.get("competitions", [])
                if not competitions:
                    continue
                comp = competitions[0]

                home_espn = away_espn = None
                home_score = away_score = None

                for competitor in comp.get("competitors", []):
                    side = competitor.get("homeAway")
                    name = competitor.get("team", {}).get("displayName", "")
                    try:
                        score = int(competitor.get("score", ""))
                    except (ValueError, TypeError):
                        continue
                    if side == "home":
                        home_espn, home_score = name, score
                    elif side == "away":
                        away_espn, away_score = name, score

                if None in (home_espn, away_espn, home_score, away_score):
                    continue

                commence = event.get("date", "")
                event_date = datetime.fromisoformat(commence.replace("Z", "+00:00"))

                if _update_espn_match(home_espn, away_espn, home_score, away_score,
                                      sport_key, event_date, conn):
                    total_updated += 1

            except Exception as e:
                log.debug(f"ESPN event parse error ({slug}): {e}")

    conn.commit()
    if total_updated:
        log.info(f"ESPN results: {sport_key} — {total_updated} matches settled")
    return total_updated


_SURFACE_BY_SPORT_KEY = {
    "Clay":    ["monte_carlo", "french_open", "roland", "madrid", "rome", "barcelona",
                "hamburg", "buenos_aires", "rio", "estoril", "geneva", "lyon",
                "marrakech", "houston", "charleston", "bogota", "istanbul"],
    "Grass":   ["wimbledon", "queens", "halle", "eastbourne", "s_hertogenbosch",
                "nottingham", "rosmalen", "newport", "bad_homburg"],
    "Carpet":  ["paris", "bercy", "vienna", "stockholm"],
}

def _surface_from_sport_key(sport_key: str) -> str:
    key_lower = sport_key.lower()
    for surface, keywords in _SURFACE_BY_SPORT_KEY.items():
        if any(kw in key_lower for kw in keywords):
            return surface
    return "Hard"  # default


def store_odds_data(events: list, sport: str, sport_key: str = ""):
    """Parse and store odds from API response."""
    conn = get_db()
    cur = conn.cursor()

    for event in events:
        match_id = event.get("id", "")
        commence_time = event.get("commence_time")
        home = event.get("home_team", "")
        away = event.get("away_team", "")

        if sport in ("tennis", "cs2"):
            surface = _surface_from_sport_key(sport_key) if sport_key else ("cs2_tier1" if sport == "cs2" else "Hard")
            match_data = {
                "match_id": match_id,
                "player1": home,
                "player2": away,
                "league": surface,
                "match_date": commence_time,
                "status": "upcoming",
            }
        else:
            match_data = {
                "match_id": match_id,
                "home_team": home,
                "away_team": away,
                "match_date": commence_time,
                "status": "upcoming",
            }

        upsert_match(cur, sport, match_data)

        # Store odds — only from target sharp books to keep table size manageable
        for bookmaker in event.get("bookmakers", []):
            if bookmaker.get("key") not in TARGET_BOOKMAKERS:
                continue
            bk_name = bookmaker.get("key")
            for market in bookmaker.get("markets", []):
                market_name = market.get("key")
                for outcome in market.get("outcomes", []):
                    cur.execute("""
                        INSERT INTO odds (match_id, bookmaker, market, selection, odds, recorded_at)
                        VALUES (%s, %s, %s, %s, %s, NOW())
                    """, (
                        match_id,
                        bk_name,
                        market_name,
                        outcome.get("name"),
                        outcome.get("price"),
                    ))

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"Stored {len(events)} {sport} events with odds")


def store_tennis_history(matches: list):
    """Store historical tennis matches for training."""
    if not matches:
        return

    conn = get_db()
    cur = conn.cursor()

    stored = 0
    for m in matches:
        try:
            tourney_date = m.get("tourney_date", "")
            if len(tourney_date) == 8:
                match_date = datetime.strptime(tourney_date, "%Y%m%d")
            else:
                continue

            match_id = f"atp_{m.get('tourney_id', '')}_{m.get('match_num', '')}"
            winner = m.get("winner_name", "")
            loser = m.get("loser_name", "")

            # Use actual surface from Sackmann CSV ("Hard"/"Clay"/"Grass"/"Carpet").
            # Fallback: infer from tournament name if surface column is missing/blank.
            raw_surface = m.get("surface", "").strip()
            if raw_surface not in ("Hard", "Clay", "Grass", "Carpet"):
                raw_surface = _surface_from_sport_key(m.get("tourney_name", ""))
            cur.execute("""
                INSERT INTO matches (sport, match_id, player1, player2, league, match_date, status, winner)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (match_id) DO UPDATE SET league = EXCLUDED.league
            """, (
                "tennis", match_id, winner, loser,
                raw_surface,
                match_date, "finished", winner,
            ))
            stored += 1
        except Exception as e:
            continue

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"Stored {stored} historical tennis matches")


async def fetch_historical_wta(session: aiohttp.ClientSession,
                               start_year: int = None) -> list:
    """
    Fetch WTA match data from Jeff Sackmann's public GitHub repo.
    Same format as ATP — adds ~1500 matches/year, improves surface Elo coverage.
    start_year defaults to current_year-1 for incremental updates.
    """
    current_year = datetime.now().year
    if start_year is None:
        start_year = current_year - 1

    years = list(range(start_year, current_year + 1))
    matches = []

    for year in years:
        url = f"{WTA_DATA_BASE}/wta_matches_{year}.csv"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    import io, csv as _csv
                    text = await resp.text()
                    reader = _csv.DictReader(io.StringIO(text))
                    year_matches = [row for row in reader if row.get("winner_name")]
                    matches.extend(year_matches)
                    log.info(f"WTA {year}: fetched {len(year_matches)} matches")
                elif resp.status != 404:
                    log.warning(f"WTA {year}: HTTP {resp.status}")
        except Exception as e:
            log.error(f"Error fetching WTA data for {year}: {e}")

    # WTA ITF + qualifying — adds Challenger-level volume for WTA
    for year in years:
        url = f"{WTA_DATA_BASE}/wta_matches_qual_itf_{year}.csv"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
                if resp.status == 200:
                    import io, csv as _csv
                    text = await resp.text()
                    reader = _csv.DictReader(io.StringIO(text))
                    itf_matches = [row for row in reader if row.get("winner_name")]
                    matches.extend(itf_matches)
                    log.info(f"WTA ITF {year}: fetched {len(itf_matches)} matches")
                elif resp.status == 404:
                    pass
                else:
                    log.warning(f"WTA ITF {year}: HTTP {resp.status}")
        except Exception as e:
            log.error(f"Error fetching WTA ITF data for {year}: {e}")

    return matches


def store_wta_history(matches: list):
    """Store historical WTA matches for training (same schema as ATP)."""
    if not matches:
        return

    conn = get_db()
    cur = conn.cursor()
    stored = 0

    for m in matches:
        try:
            tourney_date = m.get("tourney_date", "")
            if len(tourney_date) == 8:
                match_date = datetime.strptime(tourney_date, "%Y%m%d")
            else:
                continue

            match_id = f"wta_{m.get('tourney_id', '')}_{m.get('match_num', '')}"
            winner = m.get("winner_name", "")
            loser = m.get("loser_name", "")

            raw_surface = m.get("surface", "").strip()
            if raw_surface not in ("Hard", "Clay", "Grass", "Carpet"):
                raw_surface = _surface_from_sport_key(m.get("tourney_name", ""))

            cur.execute("""
                INSERT INTO matches (sport, match_id, player1, player2, league, match_date, status, winner)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (match_id) DO UPDATE SET league = EXCLUDED.league
            """, (
                "tennis", match_id, winner, loser,
                raw_surface, match_date, "finished", winner,
            ))
            stored += 1
        except Exception:
            continue

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"Stored {stored} historical WTA matches")


async def fetch_active_tennis_sports(session: aiohttp.ClientSession) -> list[str]:
    """
    Query /v4/sports to get all currently active tennis event keys.
    Falls back to the hardcoded Grand Slam list if the call fails.
    """
    if not ODDS_API_KEY:
        return SPORTS_CONFIG["tennis"]

    url = f"{ODDS_API_BASE}/sports/"
    try:
        async with session.get(
            url,
            params={"apiKey": ODDS_API_KEY},
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            if resp.status == 200:
                sports = await resp.json()
                tennis_keys = [
                    s["key"] for s in sports
                    if s.get("key", "").startswith("tennis_") and s.get("active", False)
                ]
                if tennis_keys:
                    log.info(f"Discovered {len(tennis_keys)} active tennis events: {tennis_keys}")
                    return tennis_keys
    except Exception as e:
        log.warning(f"Could not fetch active sports list: {e}")

    log.info("Falling back to hardcoded tennis sport keys")
    return SPORTS_CONFIG["tennis"]


async def fetch_active_soccer_sports(session) -> list:
    """
    Query /v4/sports to get currently active soccer sport keys, then intersect with
    SPORTS_CONFIG["soccer"]. Saves API quota by skipping off-season leagues.
    """
    if not ODDS_API_KEY:
        return SPORTS_CONFIG["soccer"]

    url = f"{ODDS_API_BASE}/sports/"
    try:
        async with session.get(
            url,
            params={"apiKey": ODDS_API_KEY},
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            if resp.status == 200:
                sports = await resp.json()
                active_keys = {s["key"] for s in sports if s.get("active", False)}
                active_soccer = [k for k in SPORTS_CONFIG["soccer"] if k in active_keys]
                skipped = len(SPORTS_CONFIG["soccer"]) - len(active_soccer)
                log.info(f"Active soccer leagues: {len(active_soccer)} active, {skipped} skipped (off-season)")
                return active_soccer if active_soccer else SPORTS_CONFIG["soccer"]
    except Exception as e:
        log.warning(f"Could not fetch active soccer sports list: {e}")

    return SPORTS_CONFIG["soccer"]


TENNISDATA_TOURNAMENTS = [
    "ausopen", "frenchopen", "wimbledon", "usopen",
    "doha", "dubai", "rotterdam", "marseille", "acapulco", "santiago",
    "miami", "houston", "barcelona", "madrid", "rome", "hamburg",
    "montecarlo", "eastbourne", "halle", "queens", "bastad",
    "washington", "toronto", "cincinnati", "metz", "tokyo", "beijing",
    "shanghai", "vienna", "paris", "stockholm", "bucharest", "marrakech",
    "munich", "geneva", "chengdu", "basle", "antwerp", "montpellier", "dallas",
]


async def _fetch_tennisdata_current_year(session: aiohttp.ClientSession):
    """
    Fetch tennis-data.co.uk CSVs for current + previous year.
    Stores results with ATP ranking (WRank/LRank) and sets data which
    Sackmann lacks — used by the O(n) tennis feature builder.
    """
    import csv as csvmod
    current_year = datetime.now().year
    years = [current_year - 1, current_year]
    conn = get_db()
    cur = conn.cursor()
    stored = 0

    for year in years:
        for t in TENNISDATA_TOURNAMENTS:
            url = f"https://www.tennis-data.co.uk/{year}/{t}.csv"
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status != 200:
                        continue
                    text = await resp.text(encoding="utf-8", errors="ignore")
                    reader = csvmod.DictReader(text.splitlines())
                    for row in reader:
                        try:
                            date_str = row.get("Date", "").strip()
                            md = None
                            for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d"):
                                try:
                                    md = datetime.strptime(date_str, fmt)
                                    break
                                except ValueError:
                                    pass
                            if md is None:
                                continue

                            winner = row.get("Winner", "").strip()
                            loser  = row.get("Loser",  "").strip()
                            if not winner or not loser:
                                continue

                            surf = row.get("Surface", "Hard").strip()
                            surf = {"Hard":"Hard","Clay":"Clay","Grass":"Grass",
                                    "Carpet":"Carpet"}.get(surf, "Hard")

                            def _f(k):
                                v = row.get(k, "").strip()
                                try:
                                    return float(v) if v else None
                                except ValueError:
                                    return None

                            wr = _f("WRank"); lr = _f("LRank")
                            ws = int(row.get("Wsets", 0) or 0)
                            ls = int(row.get("Lsets", 0) or 0)

                            match_id = (f"td_{year}_{t}_{winner[:8]}_{loser[:8]}_"
                                        f"{md.strftime('%Y%m%d')}")

                            cur.execute("""
                                INSERT INTO matches
                                    (sport, match_id, player1, player2, league, match_date,
                                     status, winner, p1_rank, p2_rank,
                                     p1_sets_won, p2_sets_won)
                                VALUES (%s,%s,%s,%s,%s,%s,'finished',%s,%s,%s,%s,%s)
                                ON CONFLICT (match_id) DO UPDATE SET
                                    p1_rank      = COALESCE(EXCLUDED.p1_rank, matches.p1_rank),
                                    p2_rank      = COALESCE(EXCLUDED.p2_rank, matches.p2_rank),
                                    p1_sets_won  = COALESCE(EXCLUDED.p1_sets_won, matches.p1_sets_won),
                                    p2_sets_won  = COALESCE(EXCLUDED.p2_sets_won, matches.p2_sets_won)
                            """, ("tennis", match_id, winner, loser, surf, md,
                                  winner, wr, lr, ws, ls))
                            stored += 1
                        except Exception:
                            continue
                await asyncio.sleep(0.1)
            except Exception as e:
                log.debug(f"tennisdata {year}/{t}: {e}")

    conn.commit()
    cur.close()
    conn.close()
    if stored:
        log.info(f"tennis-data.co.uk: upserted {stored} matches with rank/sets data")


# ── CS2 (Counter-Strike 2) ─────────────────────────────────────────────────────

# The Odds API sport key for CS2 / Counter-Strike 2
CS2_SPORT_KEY = "cs2"

# HLTV results — top-tier professional CS2/CSGO matches (tier 1/2, LAN + online)
HLTV_RESULTS_URL = "https://www.hltv.org/results"
# How many offset pages to fetch in bulk (100 results per page, ~2.5 years at tier 1)
HLTV_BULK_PAGES = 25
HISTORY_MIN_CS2 = 500


def _has_sufficient_cs2_history() -> bool:
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM matches WHERE sport = 'cs2'")
        count = cur.fetchone()[0]
        cur.close()
        conn.close()
        return count >= HISTORY_MIN_CS2
    except Exception:
        return False


def _parse_hltv_results_page(html: str) -> list[dict]:
    """
    Parse HLTV /results HTML page into a list of match dicts.
    Uses Python's built-in html.parser — no extra dependencies.
    Returns: [{date, team1, score1, team2, score2}]
    """
    from html.parser import HTMLParser

    class HLTVParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.matches = []
            self._current_date = None
            self._in_result_con = 0
            self._in_team = False
            self._in_score = False
            self._buf_team = []
            self._buf_score = []
            self._teams = []
            self._scores = []
            self._depth = 0
            self._result_depth = None

        def handle_starttag(self, tag, attrs):
            classes = dict(attrs).get("class", "") or ""
            self._depth += 1
            if "standard-headline" in classes:
                self._in_date = True
            else:
                self._in_date = False
            if "result-con" in classes:
                self._result_depth = self._depth
                self._teams, self._scores = [], []
            if self._result_depth is not None:
                if "team" in classes.split() and "team-cell" not in classes:
                    self._in_team = True
                    self._buf_team = []
                if "score-lost" in classes or "score-won" in classes or "result-score" in classes:
                    self._in_score = True
                    self._buf_score = []

        def handle_endtag(self, tag):
            if self._in_team:
                text = "".join(self._buf_team).strip()
                if text:
                    self._teams.append(text)
                self._in_team = False
            if self._in_score:
                text = "".join(self._buf_score).strip().replace("\n", "").replace(" ", "")
                if text and any(c.isdigit() for c in text):
                    # take only digit runs
                    import re
                    nums = re.findall(r'\d+', text)
                    for n in nums:
                        self._scores.append(int(n))
                self._in_score = False
            self._depth -= 1
            if self._result_depth is not None and self._depth < self._result_depth:
                # Exited the result-con div
                if len(self._teams) >= 2 and len(self._scores) >= 2 and self._current_date:
                    self.matches.append({
                        "date": self._current_date,
                        "team1": self._teams[0],
                        "score1": self._scores[0],
                        "team2": self._teams[1],
                        "score2": self._scores[1],
                    })
                self._teams, self._scores = [], []
                self._result_depth = None

        def handle_data(self, data):
            if getattr(self, "_in_date", False):
                text = data.strip()
                if text and ("Results for" in text or any(m in text for m in
                        ["January","February","March","April","May","June",
                         "July","August","September","October","November","December"])):
                    # Parse date like "Results for April 3rd 2025" or "April 3rd 2025"
                    import re
                    cleaned = re.sub(r"Results for\s*", "", text).strip()
                    cleaned = re.sub(r"(\d+)(st|nd|rd|th)", r"\1", cleaned)
                    for fmt in ("%B %d %Y", "%B %d, %Y"):
                        try:
                            from datetime import datetime as _dt
                            self._current_date = _dt.strptime(cleaned, fmt).date()
                            break
                        except ValueError:
                            pass
            if self._in_team:
                self._buf_team.append(data)
            if self._in_score:
                self._buf_score.append(data)

    parser = HLTVParser()
    parser.feed(html)
    return parser.matches


async def fetch_cs2_pandascore_history(session: aiohttp.ClientSession, api_key: str,
                                        max_pages: int = 50) -> int:
    """
    Fetch CS2 historical match results from PandaScore REST API.
    Free tier: https://pandascore.co — requires API key.
    Paginates /csgo/matches/past up to max_pages × 100 results.
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    conn = get_db()
    cur = conn.cursor()
    total = 0

    for page in range(1, max_pages + 1):
        url = f"{PANDASCORE_API_BASE}/csgo/matches/past?per_page=100&page={page}"
        try:
            async with session.get(url, headers=headers,
                                   timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 401:
                    log.warning("PandaScore CS2: 401 unauthorized — check PANDASCORE_API_KEY")
                    break
                if resp.status == 429:
                    log.warning("PandaScore CS2: 429 rate limited — stopping")
                    break
                if resp.status != 200:
                    log.warning(f"PandaScore CS2: HTTP {resp.status} on page {page}")
                    break
                matches = await resp.json()
                if not matches:
                    log.info(f"PandaScore CS2: empty page {page} — stopping")
                    break
                for m in matches:
                    try:
                        if m.get("status") != "finished":
                            continue
                        begin_at = m.get("begin_at") or ""
                        if not begin_at:
                            continue
                        match_date = begin_at[:10]
                        opponents = m.get("opponents") or []
                        if len(opponents) < 2:
                            continue
                        t1 = (opponents[0].get("opponent") or {}).get("name", "")
                        t2 = (opponents[1].get("opponent") or {}).get("name", "")
                        winner_obj = m.get("winner") or {}
                        winner = winner_obj.get("name", "")
                        if not t1 or not t2 or not winner:
                            continue
                        loser = t2 if winner == t1 else t1
                        match_id = f"ps_{m['id']}"
                        cur.execute("""
                            INSERT INTO matches (sport, match_id, player1, player2,
                                league, match_date, status, winner, home_score, away_score)
                            VALUES ('cs2', %s, %s, %s, 'cs2_tier1', %s, 'finished', %s, 1, 0)
                            ON CONFLICT (match_id) DO NOTHING
                        """, (match_id, winner, loser, match_date, winner))
                        total += 1
                    except Exception:
                        continue
                conn.commit()
                log.info(f"PandaScore CS2: page {page} — {len(matches)} matches processed")
            await asyncio.sleep(0.3)
        except Exception as e:
            log.warning(f"PandaScore CS2 fetch error on page {page}: {e}")
            break

    cur.close()
    conn.close()
    log.info(f"PandaScore CS2 bulk history: {total} matches stored")
    return total


async def fetch_cs2_bulk_history(session: aiohttp.ClientSession) -> int:
    """
    Fetch CS2/CSGO historical match results.
    Tries PandaScore first (if PANDASCORE_API_KEY is set), falls back to HLTV.
    Only top-ranked matches (rankingFilter=Top30) to ensure data quality.
    Paginates through HLTV_BULK_PAGES × 100 results.
    Gracefully skips if HLTV blocks or changes structure.
    """
    # ── PandaScore (preferred — reliable REST API) ────────────────────────────
    if PANDASCORE_API_KEY:
        log.info("CS2: using PandaScore as data source")
        count = await fetch_cs2_pandascore_history(session, PANDASCORE_API_KEY)
        if count > 0:
            return count
        log.warning("CS2: PandaScore returned 0 rows — falling back to HLTV")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml",
    }

    conn = get_db()
    cur = conn.cursor()
    total = 0

    for page in range(HLTV_BULK_PAGES):
        offset = page * 100
        url = f"{HLTV_RESULTS_URL}?offset={offset}&rankingFilter=Top30"
        try:
            async with session.get(url, headers=headers,
                                   timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 200:
                    html = await resp.text()
                    matches = _parse_hltv_results_page(html)
                    if not matches:
                        log.info(f"HLTV CS2: no matches parsed at offset {offset} — stopping")
                        break
                    for m in matches:
                        try:
                            d = m["date"]
                            t1, t2 = m["team1"], m["team2"]
                            s1, s2 = m["score1"], m["score2"]
                            if not t1 or not t2 or s1 == s2:
                                continue
                            winner = t1 if s1 > s2 else t2
                            match_id = f"hltv_{d}_{t1[:12]}_{t2[:12]}"
                            cur.execute("""
                                INSERT INTO matches (sport, match_id, player1, player2,
                                    league, match_date, status, winner)
                                VALUES ('cs2', %s, %s, %s, 'cs2_tier1', %s, 'finished', %s)
                                ON CONFLICT (match_id) DO NOTHING
                            """, (match_id, t1, t2, d, winner))
                            total += 1
                        except Exception:
                            continue
                    conn.commit()
                    log.info(f"HLTV CS2: page {page+1}/{HLTV_BULK_PAGES} — {len(matches)} matches")
                elif resp.status == 403:
                    log.warning("HLTV CS2: 403 blocked — skipping bulk CS2 history fetch")
                    break
                else:
                    log.warning(f"HLTV CS2: HTTP {resp.status} at offset {offset}")
                    break
            await asyncio.sleep(3.0)   # respectful rate limit
        except Exception as e:
            log.warning(f"HLTV CS2 fetch error at offset {offset}: {e}")
            break

    cur.close()
    conn.close()
    log.info(f"CS2 bulk history: {total} matches stored")
    return total


def store_cs2_scores(events: list):
    """Store completed CS2 matches from Odds API scores endpoint."""
    if not events:
        return
    conn = get_db()
    cur = conn.cursor()
    stored = 0
    for event in events:
        if not event.get("completed"):
            continue
        match_id = event.get("id", "")
        t1 = event.get("home_team", "")
        t2 = event.get("away_team", "")
        scores = event.get("scores") or []
        if len(scores) < 2:
            winner = t1  # default
        else:
            try:
                s1 = int(scores[0]["score"])
                s2 = int(scores[1]["score"])
                winner = t1 if s1 > s2 else (t2 if s2 > s1 else None)
            except (ValueError, KeyError):
                winner = t1
        if not winner:
            continue
        cur.execute("""
            UPDATE matches SET status='finished', winner=%s
            WHERE match_id=%s AND status != 'finished'
        """, (winner, match_id))
        stored += cur.rowcount
    conn.commit()
    cur.close()
    conn.close()
    if stored:
        log.info(f"CS2 scores: settled {stored} matches")


# ── Cricket (Cricsheet.org) ─────────────────────────────────────────────────────

def _has_sufficient_cricket_history() -> bool:
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM matches WHERE sport = 'cricket'")
        count = cur.fetchone()[0]
        cur.close(); conn.close()
        return count >= HISTORY_MIN_CRICKET
    except Exception:
        return False


async def fetch_cricsheet_zip(session: aiohttp.ClientSession, url: str) -> list[dict]:
    """
    Download a Cricsheet JSON zip and parse all match files.
    Returns a list of match info dicts extracted from each JSON file.
    Only includes completed matches with a clear winner.
    """
    import zipfile, io, json as _json

    matches = []
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=300)) as resp:
            if resp.status != 200:
                log.warning(f"Cricsheet: HTTP {resp.status} for {url}")
                return matches
            data = await resp.read()
    except Exception as e:
        log.error(f"Cricsheet download failed ({url}): {e}")
        return matches

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            json_files = [f for f in zf.namelist() if f.endswith(".json")]
            log.info(f"Cricsheet: parsing {len(json_files)} match files from {url}")
            for fname in json_files:
                try:
                    content = zf.read(fname)
                    match = _json.loads(content)
                    info = match.get("info", {})

                    teams = info.get("teams", [])
                    if len(teams) < 2:
                        continue

                    dates = info.get("dates", [])
                    if not dates:
                        continue
                    match_date_str = dates[0]

                    outcome = info.get("outcome", {})
                    winner  = outcome.get("winner", "")
                    # Skip no-result / abandoned / tied (with no super over winner)
                    if not winner:
                        continue

                    toss = info.get("toss", {})
                    event = info.get("event", {})

                    matches.append({
                        "date":          match_date_str,
                        "team1":         teams[0],
                        "team2":         teams[1],
                        "winner":        winner,
                        "toss_winner":   toss.get("winner", ""),
                        "toss_decision": toss.get("decision", ""),
                        "venue":         info.get("venue", ""),
                        "match_type":    info.get("match_type", "T20"),
                        "event_name":    event.get("name", "") if isinstance(event, dict) else "",
                        "gender":        info.get("gender", "male"),
                        "file_id":       fname.replace(".json", ""),
                    })
                except Exception:
                    continue
    except zipfile.BadZipFile as e:
        log.error(f"Cricsheet: bad zip from {url}: {e}")

    return matches


def store_cricket_history(matches: list):
    """Store historical cricket matches in the matches table."""
    if not matches:
        return
    conn = get_db()
    cur = conn.cursor()
    stored = 0

    for m in matches:
        try:
            match_date = datetime.strptime(m["date"], "%Y-%m-%d")
            # Women's teams share names with men's in Cricsheet (gender flag only);
            # suffix ' W' so they match Betfair's "X W" naming and don't merge with
            # the men's same-name team's Elo/form history.
            wsfx  = " W" if m.get("gender") == "female" else ""
            team1 = m["team1"] + wsfx
            team2 = m["team2"] + wsfx
            winner = (m["winner"] + wsfx) if m["winner"] else m["winner"]
            loser  = team2 if winner == team1 else team1

            # Derive a stable match_id from the Cricsheet file ID
            match_id = f"cricsheet_{m['file_id']}"

            # Use match_type (T20/ODI/Test) as league — this is what the feature
            # builder's FORMAT_ENC lookup needs. Event names like "IPL" are not useful here.
            league = m["match_type"] or "T20"

            cur.execute("""
                INSERT INTO matches
                    (sport, match_id, home_team, away_team, league, match_date,
                     status, winner, toss_winner, toss_decision, venue)
                VALUES (%s, %s, %s, %s, %s, %s, 'finished', %s, %s, %s, %s)
                ON CONFLICT (match_id) DO UPDATE SET
                    winner        = EXCLUDED.winner,
                    toss_winner   = EXCLUDED.toss_winner,
                    toss_decision = EXCLUDED.toss_decision,
                    venue         = EXCLUDED.venue
            """, (
                "cricket", match_id,
                team1, team2, league, match_date,
                winner,
                m.get("toss_winner", ""),
                m.get("toss_decision", ""),
                m.get("venue", "")[:200],
            ))
            stored += 1
        except Exception:
            continue

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"Stored {stored} historical cricket matches")


# ── CS2 Map-level data (PandaScore) ────────────────────────────────────────────


async def fetch_cs2_upcoming_pandascore(session: aiohttp.ClientSession, api_key: str) -> int:
    """Fetch upcoming CS2 matches from PandaScore and upsert into matches table."""
    conn = get_db()
    cur = conn.cursor()
    stored = 0
    try:
        url = f"{PANDASCORE_API_BASE}/csgo/matches/upcoming"
        params = {"api_key": api_key, "per_page": 50, "page": 1}
        async with session.get(url, params=params,
                               timeout=aiohttp.ClientTimeout(total=20)) as resp:
            if resp.status == 401:
                log.warning("PandaScore upcoming: 401 — check API key")
                return 0
            if resp.status == 403:
                log.warning("PandaScore upcoming: 403 — endpoint requires paid tier")
                return 0
            if resp.status != 200:
                log.warning(f"PandaScore upcoming: HTTP {resp.status}")
                return 0
            matches = await resp.json()

        for m in matches:
            try:
                opponents = m.get("opponents", [])
                if len(opponents) < 2:
                    continue
                t1 = opponents[0]["opponent"]["name"]
                t2 = opponents[1]["opponent"]["name"]
                begin_at = m.get("begin_at") or m.get("scheduled_at")
                if not begin_at:
                    continue
                import dateutil.parser
                match_date = dateutil.parser.parse(begin_at)
                match_id = f"ps_cs2_{m['id']}"
                league = m.get("league", {}).get("name", "cs2_tier1")
                cur.execute("""
                    INSERT INTO matches (match_id, sport, player1, player2, league,
                                        match_date, status, is_home_first)
                    VALUES (%s, 'cs2', %s, %s, %s, %s, 'upcoming', 0)
                    ON CONFLICT (match_id) DO UPDATE
                      SET player1 = EXCLUDED.player1,
                          player2 = EXCLUDED.player2,
                          match_date = EXCLUDED.match_date,
                          status = CASE WHEN matches.status = 'finished'
                                        THEN 'finished' ELSE 'upcoming' END
                """, (match_id, t1, t2, league, match_date))
                stored += 1
            except Exception as e:
                log.debug(f"PandaScore upcoming CS2 match skip: {e}")
        conn.commit()
    except Exception as e:
        log.warning(f"PandaScore CS2 upcoming fetch error: {e}")
    finally:
        cur.close()
        conn.close()
    return stored


async def fetch_cs2_recent_results_pandascore(session: aiohttp.ClientSession, api_key: str) -> int:
    """Fetch recent CS2 results from PandaScore and settle matches in DB."""
    conn = get_db()
    cur = conn.cursor()
    settled = 0
    try:
        url = f"{PANDASCORE_API_BASE}/csgo/matches/past"
        params = {"api_key": api_key, "per_page": 50, "page": 1,
                  "sort": "-begin_at", "filter[status]": "finished"}
        async with session.get(url, params=params,
                               timeout=aiohttp.ClientTimeout(total=20)) as resp:
            if resp.status in (401, 403):
                return 0
            if resp.status != 200:
                return 0
            matches = await resp.json()

        for m in matches:
            try:
                match_id = f"ps_cs2_{m['id']}"
                winner_obj = m.get("winner")
                if not winner_obj:
                    continue
                winner_name = winner_obj.get("name", "")
                cur.execute("""
                    UPDATE matches SET status = 'finished', winner = %s
                    WHERE match_id = %s AND status = 'upcoming'
                """, (winner_name, match_id))
                if cur.rowcount:
                    settled += 1
            except Exception as e:
                log.debug(f"PandaScore CS2 settle skip: {e}")
        conn.commit()
    except Exception as e:
        log.warning(f"PandaScore CS2 results fetch error: {e}")
    finally:
        cur.close()
        conn.close()
    return settled


async def fetch_cs2_maps_pandascore(session: aiohttp.ClientSession,
                                    api_key: str, max_pages: int = 30) -> int:
    """
    Fetch individual CS2 map (game) results from PandaScore /csgo/games/past.
    Stores one row per map in the cs2_maps table.
    """
    if not api_key:
        log.warning("CS2 maps: PANDASCORE_API_KEY not set — skipping map history")
        return 0

    headers = {"Authorization": f"Bearer {api_key}"}
    conn = get_db()
    cur = conn.cursor()
    total = 0

    for page in range(1, max_pages + 1):
        url = f"{PANDASCORE_API_BASE}/csgo/games/past?per_page=100&page={page}"
        try:
            async with session.get(url, headers=headers,
                                   timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 401:
                    log.warning("PandaScore maps: 401 — check API key"); break
                if resp.status == 429:
                    log.warning("PandaScore maps: rate limited — stopping"); break
                if resp.status != 200:
                    log.warning(f"PandaScore maps: HTTP {resp.status} page {page}"); break
                games = await resp.json()
                if not games:
                    break
                for g in games:
                    try:
                        if g.get("status") != "finished":
                            continue
                        begin_at = (g.get("begin_at") or "")[:10]
                        if not begin_at:
                            continue

                        match_id_raw = g.get("match_id") or g.get("match", {}).get("id")
                        if not match_id_raw:
                            continue
                        match_id = f"ps_{match_id_raw}"

                        map_info = g.get("map") or {}
                        map_name = map_info.get("name", "Unknown") if isinstance(map_info, dict) else "Unknown"
                        map_number = g.get("position") or g.get("game_number") or 1

                        winner_obj = g.get("winner") or {}
                        winner_name = winner_obj.get("name", "") if isinstance(winner_obj, dict) else ""
                        if not winner_name:
                            continue

                        teams_data = g.get("teams") or []
                        if len(teams_data) < 2:
                            continue
                        t1_obj   = (teams_data[0].get("team") or {})
                        t2_obj   = (teams_data[1].get("team") or {})
                        t1_name  = t1_obj.get("name", "") if isinstance(t1_obj, dict) else ""
                        t2_name  = t2_obj.get("name", "") if isinstance(t2_obj, dict) else ""
                        t1_score = teams_data[0].get("score", 0) or 0
                        t2_score = teams_data[1].get("score", 0) or 0

                        if not t1_name or not t2_name:
                            continue

                        # Ensure the parent match exists; skip map if not (FK constraint)
                        cur.execute("SELECT 1 FROM matches WHERE match_id = %s", (match_id,))
                        if not cur.fetchone():
                            # Insert a placeholder match row so the FK is satisfied
                            loser = t2_name if winner_name == t1_name else t1_name
                            cur.execute("""
                                INSERT INTO matches
                                    (sport, match_id, player1, player2, league,
                                     match_date, status, winner)
                                VALUES ('cs2', %s, %s, %s, 'cs2_tier1', %s, 'finished', %s)
                                ON CONFLICT (match_id) DO NOTHING
                            """, (match_id, winner_name, loser, begin_at, winner_name))

                        cur.execute("""
                            INSERT INTO cs2_maps
                                (match_id, map_number, map_name, team1, team2,
                                 team1_score, team2_score, winner, match_date)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (match_id, map_number) DO UPDATE SET
                                winner      = EXCLUDED.winner,
                                team1_score = EXCLUDED.team1_score,
                                team2_score = EXCLUDED.team2_score,
                                map_name    = EXCLUDED.map_name
                        """, (match_id, map_number, map_name,
                              t1_name, t2_name, t1_score, t2_score,
                              winner_name, begin_at))
                        total += 1
                    except Exception:
                        continue

                conn.commit()
                log.info(f"PandaScore CS2 maps: page {page} — {len(games)} games processed")
            await asyncio.sleep(0.3)
        except Exception as e:
            log.warning(f"PandaScore CS2 maps error page {page}: {e}")
            break

    cur.close()
    conn.close()
    log.info(f"CS2 map history: {total} map rows stored")
    return total


# ── Golf (DataGolf API + Odds API H2H markets) ──────────────────────────────────

async def fetch_golf_matchups_datagolf(session: aiohttp.ClientSession) -> int:
    """
    Fetch historical golf H2H matchup results from DataGolf API.
    Requires DATAGOLF_API_KEY.  Each matchup is stored as a player1 vs player2 row.
    Falls back gracefully if key is absent.
    """
    if not DATAGOLF_API_KEY:
        log.info("Golf: DATAGOLF_API_KEY not set — skipping DataGolf history")
        return 0

    conn = get_db()
    cur = conn.cursor()
    total = 0

    # Fetch historical event list first
    try:
        url = f"{DATAGOLF_BASE}/historical-odds/matchups?tour=pga&file_format=json&key={DATAGOLF_API_KEY}"
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            if resp.status == 401:
                log.warning("DataGolf: 401 — invalid API key"); conn.close(); return 0
            if resp.status != 200:
                log.warning(f"DataGolf: HTTP {resp.status}"); conn.close(); return 0
            data = await resp.json()
    except Exception as e:
        log.error(f"DataGolf matchups fetch failed: {e}")
        conn.close()
        return 0

    # DataGolf matchup response: list of {event_name, course, date, matchups: [{p1,p2,winner,...}]}
    events = data if isinstance(data, list) else data.get("matchups", [])
    for event in events:
        try:
            event_name = event.get("event_name", "Unknown")
            course     = event.get("course", event_name)
            date_str   = event.get("event_date") or event.get("date", "")
            matchups   = event.get("matchups") or []

            if not date_str or not matchups:
                continue

            try:
                match_date = datetime.strptime(date_str[:10], "%Y-%m-%d")
            except ValueError:
                continue

            for mu in matchups:
                p1     = mu.get("p1_player_name") or mu.get("player1", "")
                p2     = mu.get("p2_player_name") or mu.get("player2", "")
                winner = mu.get("winner", "")
                if not p1 or not p2 or not winner:
                    continue

                match_id = (f"dg_{event_name[:20]}_{date_str[:10]}_"
                            f"{p1[:8].replace(' ','_')}_{p2[:8].replace(' ','_')}")

                cur.execute("""
                    INSERT INTO matches
                        (sport, match_id, player1, player2, league, match_date,
                         status, winner)
                    VALUES ('golf', %s, %s, %s, %s, %s, 'finished', %s)
                    ON CONFLICT (match_id) DO UPDATE SET winner = EXCLUDED.winner
                """, (match_id, p1, p2, course, match_date, winner))
                total += 1
        except Exception:
            continue

    conn.commit()
    cur.close()
    conn.close()
    log.info(f"DataGolf: stored {total} golf H2H matchup results")
    return total


async def fetch_golf_odds(session: aiohttp.ClientSession) -> None:
    """
    Fetch golf H2H matchup odds from The Odds API.
    Golf markets on Odds API are primarily outright winner; H2H props vary by event.
    Stores whatever h2h market is available.
    """
    if not ODDS_API_KEY:
        return
    for sport_key in SPORTS_CONFIG.get("golf", []):
        events = await fetch_odds(session, sport_key)
        if events:
            store_odds_data(events, "golf", sport_key=sport_key)
        await asyncio.sleep(1)


# ── Betfair Exchange odds feed ────────────────────────────────────────────────

# Betfair event type IDs
# Betfair event type IDs and markets to fetch per sport
_BF_SPORT_CONFIG = {
    "1": {  # Soccer
        "sport": "soccer",
        "markets": ["MATCH_ODDS", "OVER_UNDER_25", "ASIAN_HANDICAP", "CORNERS"],
    },
    "2": {  # Tennis
        "sport": "tennis",
        "markets": ["MATCH_ODDS"],  # set_betting/number_of_sets disabled (losing + unvalidatable CLV)
    },
    "4": {  # Cricket
        "sport": "cricket",
        "markets": ["MATCH_ODDS"],
    },
    "27454571": {  # Esports — CS2 (and other titles; we filter to cs2 by match context)
        "sport": "cs2",
        "markets": ["MATCH_ODDS"],
    },
    "26420387": {  # Mixed Martial Arts / UFC
        "sport": "mma",
        "markets": ["MATCH_ODDS"],
    },
    "3503": {  # Darts (PDC/BDO events)
        "sport": "darts",
        "markets": ["MATCH_ODDS"],
    },
}

# Sports whose participants use player1/player2 columns (no home/away concept)
_BF_PLAYER_SPORTS = {"tennis", "cricket", "cs2", "mma", "darts", "golf"}


def _bf_fuzzy_link_match(cur, sport: str, p1: str, p2: str, start_time) -> str:
    """Fuzzy-match (p1, p2) against upcoming matches in DB. Returns match_id or None."""
    from difflib import SequenceMatcher

    def _sim(a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()

    if start_time is not None:
        # Restrict candidates to matches near the Betfair event's start time so
        # same-name events on different days can't be merged into one match row.
        cur.execute("""
            SELECT match_id,
                   COALESCE(player1, home_team, '') AS n1,
                   COALESCE(player2, away_team, '') AS n2
            FROM matches
            WHERE sport = %s AND status = 'upcoming'
              AND match_date BETWEEN %s::timestamptz - INTERVAL '12 hours'
                                 AND %s::timestamptz + INTERVAL '12 hours'
        """, (sport, start_time, start_time))
    else:
        cur.execute("""
            SELECT match_id,
                   COALESCE(player1, home_team, '') AS n1,
                   COALESCE(player2, away_team, '') AS n2
            FROM matches
            WHERE sport = %s AND status = 'upcoming'
              AND match_date > NOW() - INTERVAL '1 hour'
              AND match_date < NOW() + INTERVAL '168 hours'
        """, (sport,))
    rows = cur.fetchall()

    best_score = 0.0
    best_id    = None
    for match_id, n1, n2 in rows:
        score = max(
            min(_sim(p1, n1), _sim(p2, n2)),
            min(_sim(p1, n2), _sim(p2, n1)),
        )
        if score > best_score:
            best_score = score
            best_id    = match_id

    return best_id if best_score >= 0.70 else None


def _bf_link_by_event(cur, sport: str, event_id: str):
    """Return match_id already linked to a Betfair event_id, or None."""
    cur.execute(
        "SELECT match_id FROM matches WHERE sport = %s AND betfair_event_id = %s LIMIT 1",
        (sport, event_id),
    )
    row = cur.fetchone()
    return row[0] if row else None


def _bf_soccer_teams(runners: list) -> tuple:
    """Extract home/away team names from MATCH_ODDS runners, skipping The Draw."""
    teams = [r["name"] for r in runners if "draw" not in r["name"].lower()]
    if len(teams) >= 2:
        return teams[0], teams[1]
    return runners[0]["name"], runners[-1]["name"]


def _bf_normalize_selection(name: str, market_type: str) -> tuple:
    """Map Betfair runner name to (selection, db_market) for the odds table."""
    n = name.lower()
    if market_type == "OVER_UNDER_25":
        if "over" in n:
            return "Over", "ou25"
        if "under" in n:
            return "Under", "ou25"
        return name, "ou25"
    if market_type == "ASIAN_HANDICAP":
        # Runner names like "Team Name -0.5" or "Team Name +0.5" — store as-is
        return name, "asian_handicap"
    if market_type == "CORNERS":
        if "over" in n:
            return "Over", "corners_ou"
        if "under" in n:
            return "Under", "corners_ou"
        return name, "corners_ou"
    if market_type == "SET_BETTING":
        # Runner names like "Player Name 2-0" / "Player Name 2-1" — store verbatim
        return name, "set_betting"
    if market_type == "NUMBER_OF_SETS":
        # "Two Sets" / "Three Sets"
        return name, "number_of_sets"
    # MATCH_ODDS
    if "draw" in n or n == "the draw":
        return "Draw", "h2h"
    return name, "h2h"


def settle_betfair_results() -> int:
    """Mark past Betfair stub matches (bf_<market_id>) finished via exchange results.

    Betfair reports the winner once a market CLOSES. For matches that started but
    are still flagged 'upcoming', look up the settled result and record the winner
    so paper/live bets on them can settle and CLV can be captured. Markets not yet
    closed are skipped and retried next cycle.
    """
    try:
        from src.execution.betfair_client import BetfairClient
        client = BetfairClient()
    except Exception as e:
        log.warning(f"Betfair result settlement: login failed ({e}) — skipping")
        return 0

    conn = get_db()
    settled = 0
    voided = 0
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT match_id, COALESCE(player1, home_team) AS n1,
                              COALESCE(player2, away_team) AS n2
            FROM matches
            WHERE status = 'upcoming'
              AND match_id LIKE 'bf_%'
              AND match_date < NOW()
              AND match_date > NOW() - INTERVAL '7 days'
            ORDER BY match_date
            LIMIT 300
        """)
        rows = cur.fetchall()
        if not rows:
            return 0

        # match_id is 'bf_<market_id>'
        mid_to_match = {r[0][3:]: r[0] for r in rows}
        outcomes = client.fetch_market_results(list(mid_to_match.keys()))

        for market_id, runner_status in outcomes.items():
            match_id = mid_to_match.get(market_id)
            if not match_id:
                continue
            winners = [sid for sid, st in runner_status.items() if st == "WINNER"]
            removed = [sid for sid, st in runner_status.items() if st == "REMOVED"]

            # Void pending bets whose selection was withdrawn (REMOVED) — stake back
            if removed:
                cur.execute("""
                    UPDATE bets SET status = 'void', pnl = 0, settled_at = NOW()
                    WHERE match_id = %s AND status = 'pending' AND selection IN (
                        SELECT selection FROM odds
                        WHERE match_id = %s AND selection_id = ANY(%s))
                """, (match_id, match_id, removed))
                voided += cur.rowcount

            if winners:
                cur.execute("""
                    SELECT selection FROM odds
                    WHERE match_id = %s AND selection_id = %s LIMIT 1
                """, (match_id, winners[0]))
                r = cur.fetchone()
                if not r:
                    continue  # no stored selection_id mapping (legacy) — skip
                cur.execute("""
                    UPDATE matches SET winner = %s, status = 'finished'
                    WHERE match_id = %s AND status = 'upcoming'
                """, (r[0], match_id))
                settled += cur.rowcount
            else:
                # CLOSED with no winner (all runners removed) -> void the match + bets
                cur.execute("UPDATE matches SET status = 'void' WHERE match_id = %s AND status = 'upcoming'", (match_id,))
                cur.execute("UPDATE bets SET status = 'void', pnl = 0, settled_at = NOW() WHERE match_id = %s AND status = 'pending'", (match_id,))
                voided += cur.rowcount

        conn.commit()
        if settled or voided:
            log.info(f"Betfair results: marked {settled} finished, voided {voided}")
    except Exception as e:
        conn.rollback()
        log.warning(f"Betfair result settlement failed (non-fatal): {e}")
    finally:
        conn.close()
    return settled


def fetch_betfair_odds(hours_ahead: int = 168) -> int:
    """
    Pull upcoming markets from Betfair Exchange for all configured sports:
      Soccer:  MATCH_ODDS (h2h) + OVER_UNDER_25 (ou25) + ASIAN_HANDICAP + CORNERS
      Tennis:  MATCH_ODDS
      Cricket: MATCH_ODDS
      CS2:     MATCH_ODDS (tier-1 esports events only)
      MMA:     MATCH_ODDS (UFC and major promotions)
      Darts:   MATCH_ODDS (PDC/BDO events)

    Adds betfair_event_id column to matches on first run (schema migration).
    Returns total count of odds rows stored.
    """
    try:
        from src.execution.betfair_client import BetfairClient
        client = BetfairClient()
    except Exception as e:
        log.warning(f"Betfair odds fetch: login failed ({e}) — skipping")
        return 0

    conn = get_db()
    cur  = conn.cursor()

    # One-time schema migration: add betfair_event_id column if absent
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name='matches' AND column_name='betfair_event_id'
    """)
    if not cur.fetchone():
        cur.execute("ALTER TABLE matches ADD COLUMN betfair_event_id TEXT")
        conn.commit()
        log.info("Betfair: added betfair_event_id column to matches table")

    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name='odds' AND column_name='selection_id'
    """)
    if not cur.fetchone():
        cur.execute("ALTER TABLE odds ADD COLUMN selection_id BIGINT")
        conn.commit()
        log.info("Betfair: added selection_id column to odds table")

    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name='odds' AND column_name='betfair_market_id'
    """)
    if not cur.fetchone():
        cur.execute("ALTER TABLE odds ADD COLUMN betfair_market_id TEXT")
        conn.commit()
        log.info("Betfair: added betfair_market_id column to odds table")

    total = 0
    recorded_at = datetime.utcnow()

    for event_type_id, cfg in _BF_SPORT_CONFIG.items():
        sport     = cfg["sport"]
        mkt_types = cfg["markets"]

        try:
            markets = client.list_markets(
                event_type_ids=[event_type_id],
                market_type_codes=mkt_types,
                hours_ahead=hours_ahead,
            )
            if not markets:
                log.info(f"Betfair: no upcoming {sport} markets")
                continue

            # Time-aware liquidity floor: markets >24h out have little matched
            # volume yet (money arrives near start), but their EARLY lines are
            # where CLV is earned (lead-time analysis 2026-07-26: avg CLV +2.7%
            # at 24h+ lead vs ~0 near close). Keep the strict GBP200 floor for
            # near-start markets (junk filter) and use a low floor for far ones.
            _now = datetime.utcnow()
            def _hrs_out(m):
                st = m.get("start_time")
                if st is None:
                    return 0.0  # unknown start -> treat as near (strict floor)
                if isinstance(st, str):
                    try:
                        st = datetime.fromisoformat(st.replace("Z", "+00:00"))
                    except ValueError:
                        return 0.0
                if st.tzinfo is not None:
                    st = st.replace(tzinfo=None)
                return (st - _now).total_seconds() / 3600.0

            near_ids = [m["market_id"] for m in markets if _hrs_out(m) < 24]
            far_ids  = [m["market_id"] for m in markets if _hrs_out(m) >= 24]
            odds_by_mkt = client.fetch_market_odds(near_ids)
            if far_ids:
                far_floor = float(os.getenv("BF_FAR_MIN_MATCHED_GBP", "20"))
                odds_by_mkt.update(
                    client.fetch_market_odds(far_ids, min_matched_gbp=far_floor))
                log.info(f"Betfair {sport}: {len(near_ids)} near + "
                         f"{len(far_ids)} far markets (early-line floor GBP{far_floor:.0f})")

            # Group by Betfair event_id so MATCH_ODDS + OVER_UNDER_25 share a match row
            events: dict = {}
            for mkt in markets:
                eid = str(mkt.get("event_id") or mkt["market_id"])
                events.setdefault(eid, []).append(mkt)

            for event_id, event_markets in events.items():
                # Split by market_type (returned from Betfair catalogue)
                h2h_mkts  = [m for m in event_markets
                              if m.get("market_type", "MATCH_ODDS") == "MATCH_ODDS"]
                ou_mkts   = [m for m in event_markets
                              if m.get("market_type") == "OVER_UNDER_25"]
                ah_mkts   = [m for m in event_markets
                              if m.get("market_type") == "ASIAN_HANDICAP"]
                cor_mkts  = [m for m in event_markets
                              if m.get("market_type") == "CORNERS"]
                sb_mkts   = [m for m in event_markets
                              if m.get("market_type") == "SET_BETTING"]
                ns_mkts   = [m for m in event_markets
                              if m.get("market_type") == "NUMBER_OF_SETS"]

                # ── Resolve or create the match stub ──────────────────────
                match_id = _bf_link_by_event(cur, sport, event_id)

                if match_id is None and h2h_mkts:
                    h2h     = h2h_mkts[0]
                    runners = h2h["runners"]
                    start_t = h2h["start_time"]

                    if sport == "soccer":
                        home, away = _bf_soccer_teams(runners)
                    else:
                        non_draw = [r["name"] for r in runners
                                    if "draw" not in r["name"].lower()]
                        home = non_draw[0] if len(non_draw) >= 1 else runners[0]["name"]
                        away = non_draw[1] if len(non_draw) >= 2 else runners[-1]["name"]

                    match_id = _bf_fuzzy_link_match(cur, sport, home, away, start_t)

                    if match_id is None:
                        match_id = f"bf_{h2h['market_id']}"
                        name_col = ("player1, player2"
                                    if sport in _BF_PLAYER_SPORTS
                                    else "home_team, away_team")
                        cur.execute(f"""
                            INSERT INTO matches
                                (sport, match_id, {name_col}, match_date,
                                 status, betfair_event_id)
                            VALUES (%s, %s, %s, %s, %s, 'upcoming', %s)
                            ON CONFLICT (match_id) DO UPDATE
                                SET betfair_event_id = EXCLUDED.betfair_event_id
                        """, (sport, match_id, home, away, start_t, event_id))
                        log.debug(f"Betfair: stub match {match_id} ({home} v {away})")
                    else:
                        cur.execute(
                            "UPDATE matches SET betfair_event_id = %s WHERE match_id = %s",
                            (event_id, match_id),
                        )

                if match_id is None:
                    log.debug(f"Betfair: could not resolve match for event {event_id} ({sport})")
                    continue

                # Keep match_date in sync with Betfair's (re)scheduled start time —
                # grass quali etc. gets moved, and a stale date makes a future match
                # look overdue and can trip the stale-match expiry.
                if h2h_mkts and h2h_mkts[0].get("start_time"):
                    cur.execute(
                        "UPDATE matches SET match_date = %s "
                        "WHERE match_id = %s AND status = 'upcoming' "
                        "AND match_date IS DISTINCT FROM %s",
                        (h2h_mkts[0]["start_time"], match_id, h2h_mkts[0]["start_time"]),
                    )

                # ── Store h2h odds ─────────────────────────────────────────
                for mkt in h2h_mkts:
                    mkt_odds  = odds_by_mkt.get(mkt["market_id"], [])
                    sel_price = {o["selection_id"]: o["back_price"] for o in mkt_odds}
                    for runner in mkt["runners"]:
                        price = sel_price.get(runner["selection_id"])
                        if not price:
                            continue
                        selection, db_market = _bf_normalize_selection(
                            runner["name"], "MATCH_ODDS"
                        )
                        cur.execute("""
                            INSERT INTO odds
                                (match_id, bookmaker, market, selection, odds,
                                 recorded_at, selection_id)
                            VALUES (%s, 'betfair_ex', %s, %s, %s, %s, %s)
                        """, (match_id, db_market, selection, price, recorded_at,
                              runner["selection_id"]))
                        total += 1

                # ── Store ou25 odds ────────────────────────────────────────
                for mkt in ou_mkts:
                    mkt_odds  = odds_by_mkt.get(mkt["market_id"], [])
                    sel_price = {o["selection_id"]: o["back_price"] for o in mkt_odds}
                    for runner in mkt["runners"]:
                        price = sel_price.get(runner["selection_id"])
                        if not price:
                            continue
                        selection, db_market = _bf_normalize_selection(
                            runner["name"], "OVER_UNDER_25"
                        )
                        cur.execute("""
                            INSERT INTO odds
                                (match_id, bookmaker, market, selection, odds, recorded_at)
                            VALUES (%s, 'betfair_ex', %s, %s, %s, %s)
                        """, (match_id, db_market, selection, price, recorded_at))
                        total += 1

                # ── Store Asian Handicap odds ──────────────────────────────
                for mkt in ah_mkts:
                    mkt_odds  = odds_by_mkt.get(mkt["market_id"], [])
                    sel_price = {o["selection_id"]: o["back_price"] for o in mkt_odds}
                    for runner in mkt["runners"]:
                        price = sel_price.get(runner["selection_id"])
                        if not price:
                            continue
                        selection, db_market = _bf_normalize_selection(
                            runner["name"], "ASIAN_HANDICAP"
                        )
                        cur.execute("""
                            INSERT INTO odds
                                (match_id, bookmaker, market, selection, odds, recorded_at)
                            VALUES (%s, 'betfair_ex', %s, %s, %s, %s)
                        """, (match_id, db_market, selection, price, recorded_at))
                        total += 1

                # ── Store Corners odds ─────────────────────────────────────
                for mkt in cor_mkts:
                    mkt_odds  = odds_by_mkt.get(mkt["market_id"], [])
                    sel_price = {o["selection_id"]: o["back_price"] for o in mkt_odds}
                    for runner in mkt["runners"]:
                        price = sel_price.get(runner["selection_id"])
                        if not price:
                            continue
                        selection, db_market = _bf_normalize_selection(
                            runner["name"], "CORNERS"
                        )
                        cur.execute("""
                            INSERT INTO odds
                                (match_id, bookmaker, market, selection, odds, recorded_at)
                            VALUES (%s, 'betfair_ex', %s, %s, %s, %s)
                        """, (match_id, db_market, selection, price, recorded_at))
                        total += 1

                # ── Store tennis derivatives (Set Betting / Number of Sets) ──
                # selection_id + betfair_market_id are stored so these bets can
                # settle against their OWN market result (not the match winner).
                for grp, mtype in ((sb_mkts, "SET_BETTING"), (ns_mkts, "NUMBER_OF_SETS")):
                    for mkt in grp:
                        mkt_odds  = odds_by_mkt.get(mkt["market_id"], [])
                        sel_price = {o["selection_id"]: o["back_price"] for o in mkt_odds}
                        for runner in mkt["runners"]:
                            price = sel_price.get(runner["selection_id"])
                            if not price:
                                continue
                            selection, db_market = _bf_normalize_selection(
                                runner["name"], mtype
                            )
                            cur.execute("""
                                INSERT INTO odds
                                    (match_id, bookmaker, market, selection, odds,
                                     recorded_at, selection_id, betfair_market_id)
                                VALUES (%s, 'betfair_ex', %s, %s, %s, %s, %s, %s)
                            """, (match_id, db_market, selection, price, recorded_at,
                                  runner["selection_id"], mkt["market_id"]))
                            total += 1

            conn.commit()
            log.info(f"Betfair: {sport} — {total} odds stored across {len(events)} events")

        except Exception as e:
            log.error(f"Betfair odds fetch ({sport}): {e}", exc_info=True)
            conn.rollback()

    cur.close()
    conn.close()
    log.info(f"Betfair Exchange odds: {total} prices stored total")
    return total



async def fetch_mma_history_espn(session: aiohttp.ClientSession) -> int:
    """
    Pull historical UFC/MMA results from ESPN's public API and store in matches table.
    Covers UFC events from the past 2 years. Returns count of matches stored.
    TODO: ESPN MMA API coverage is limited to recent events — supplement with
          manual CSV imports from tapology.com or ufcstats.com for deeper history.
    """
    conn = get_db()
    cur  = conn.cursor()
    stored = 0
    base = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc"

    try:
        async with session.get(
            f"{base}/scoreboard",
            params={"limit": 100, "dates": "20240101-20261231"},
            timeout=aiohttp.ClientTimeout(total=20),
        ) as resp:
            if resp.status != 200:
                log.warning(f"ESPN MMA scoreboard returned {resp.status}")
                return 0
            data = await resp.json()

        events = data.get("events", [])
        for event in events:
            event_date = event.get("date", "")
            competitions = event.get("competitions", [])
            for comp in competitions:
                competitors = comp.get("competitors", [])
                if len(competitors) < 2:
                    continue
                c1, c2 = competitors[0], competitors[1]
                p1 = c1.get("athlete", {}).get("displayName", c1.get("displayName", ""))
                p2 = c2.get("athlete", {}).get("displayName", c2.get("displayName", ""))
                if not p1 or not p2:
                    continue

                winner = None
                status = comp.get("status", {}).get("type", {}).get("name", "")
                if status in ("STATUS_FINAL", "STATUS_FULL_TIME"):
                    for c in competitors:
                        if c.get("winner"):
                            winner = c.get("athlete", {}).get("displayName",
                                           c.get("displayName", ""))
                            break

                match_id = f"espn_mma_{comp.get('id', '')}"
                db_status = "finished" if winner else "upcoming"

                cur.execute("""
                    INSERT INTO matches
                        (sport, match_id, player1, player2, match_date, status, winner)
                    VALUES ('mma', %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (match_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        winner = COALESCE(EXCLUDED.winner, matches.winner)
                """, (match_id, p1, p2, event_date or None, db_status, winner))
                stored += 1

        conn.commit()
        log.info(f"ESPN MMA: stored/updated {stored} match records")
    except Exception as e:
        log.warning(f"ESPN MMA fetch failed: {e}")
        conn.rollback()
    finally:
        cur.close()
        conn.close()
    return stored

def _prune_stale_data():
    """Hygiene pass: cap odds-table growth and retire dead 'upcoming' matches.

      * Delete odds whose recorded_at is older than 7 days (snapshots are only
        useful around match time; CLV closing lines are captured at settlement).
      * Delete odds for matches that finished or whose match_date is >24h past.
      * Mark 'upcoming' matches as 'expired' once their start time is >24h past
        and they carry no open paper/live bet — they will never settle and only
        pollute the fuzzy-link candidate pool.
    """
    conn = get_db()
    try:
        cur = conn.cursor()

        cur.execute("DELETE FROM odds WHERE recorded_at < NOW() - INTERVAL '7 days'")
        pruned_age = cur.rowcount

        cur.execute("""
            DELETE FROM odds o
            USING matches m
            WHERE o.match_id = m.match_id
              AND (m.status = 'finished' OR m.match_date < NOW() - INTERVAL '24 hours')
        """)
        pruned_dead = cur.rowcount

        cur.execute("""
            UPDATE matches m
            SET status = 'expired'
            WHERE m.status = 'upcoming'
              AND m.match_date < NOW() - INTERVAL '24 hours'
              AND NOT EXISTS (
                  SELECT 1 FROM bets b
                  WHERE b.match_id = m.match_id AND b.status = 'pending'
              )
        """)
        expired = cur.rowcount

        conn.commit()
        log.info(
            f"Hygiene: pruned {pruned_age} aged + {pruned_dead} dead odds rows, "
            f"expired {expired} stale matches"
        )
    except Exception as e:
        conn.rollback()
        log.warning(f"Hygiene pass failed (non-fatal): {e}")
    finally:
        conn.close()


async def run_fetch():
    """Main fetch pipeline."""
    log.info("=== Starting data fetch pipeline ===")

    _prune_stale_data()

    sufficient = _has_sufficient_history()

    async with aiohttp.ClientSession() as session:
        # ── Bulk historical load (first run only) ───────────────────────────
        if not sufficient:
            log.info("Insufficient history — running bulk historical load...")

            # Soccer: football-data.co.uk CSVs, ~14 seasons × 5 leagues
            await fetch_soccer_bulk_history(session)

            # Tennis ATP: Sackmann dataset from ATP_BULK_START_YEAR
            tennis_bulk = await fetch_historical_tennis(session, start_year=ATP_BULK_START_YEAR)
            store_tennis_history(tennis_bulk)

            # Tennis WTA: Sackmann WTA dataset from ATP_BULK_START_YEAR
            wta_bulk = await fetch_historical_wta(session, start_year=ATP_BULK_START_YEAR)
            store_wta_history(wta_bulk)

        # ── Daily live odds fetch (upcoming matches) ─────────────────────────
        active_soccer = await fetch_active_soccer_sports(session)
        for sport_key in active_soccer:
            events = await fetch_odds(session, sport_key)
            if events:
                store_odds_data(events, "soccer")
            await asyncio.sleep(1)

        # Soccer recent results via Football-Data.org API (supplements bulk)
        for sport_key, league_id in FOOTBALL_DATA_LEAGUES.items():
            hist = await fetch_soccer_stats(session, league_id)
            if hist:
                store_soccer_history(hist, sport_key)
            await asyncio.sleep(1)

        # Soccer scores — update completed Odds API matches to 'finished' + cross-ID sync
        # 7-day window catches matches that settle later than expected
        conn_scores = get_db()
        for sport_key in active_soccer:
            await fetch_scores(session, sport_key, "soccer", days_from=7)
            # ESPN fallback: covers leagues not in football-data.org and survives Odds API quota exhaustion
            if sport_key in ESPN_LEAGUE_SLUGS:
                await fetch_results_espn(session, sport_key, conn_scores, days_back=7)
            await asyncio.sleep(0.5)
        conn_scores.close()

        # Tennis odds — discover active events dynamically, Grand Slams as fallback
        active_tennis = await fetch_active_tennis_sports(session)
        for sport_key in active_tennis:
            events = await fetch_odds(session, sport_key)
            if events:
                store_odds_data(events, "tennis", sport_key=sport_key)
            # 7-day window so late-settled tennis matches are caught
            await fetch_scores(session, sport_key, "tennis", days_from=7)
            await asyncio.sleep(1)

        # Betfair Exchange odds — direct from exchange, covers ATP/WTA/Cricket
        # Run before Sackmann incremental so newly discovered matches get history context
        betfair_stored = fetch_betfair_odds()
        log.info(f"Betfair Exchange odds: {betfair_stored} prices stored")

        # MMA historical results (ESPN public API — free, no key)
        await fetch_mma_history_espn(session)

        # Tennis ATP: incremental update (last 2 years) with correct surface column
        tennis_recent = await fetch_historical_tennis(session)
        store_tennis_history(tennis_recent)

        # Tennis WTA: incremental update — adds ~1500 matches/year, improves surface coverage
        wta_recent = await fetch_historical_wta(session)
        store_wta_history(wta_recent)

        # Tennis-data.co.uk: fetch current-year results with ranking + sets data
        # Supplements Sackmann data with p1_rank, p2_rank, p1_sets_won, p2_sets_won
        await _fetch_tennisdata_current_year(session)

        # ── CS2 ──────────────────────────────────────────────────────────────
        if not _has_sufficient_cs2_history():
            log.info("CS2: insufficient history — running HLTV bulk fetch…")
            await fetch_cs2_bulk_history(session)

        # CS2 upcoming matches — PandaScore (Odds API dropped CS2 support)
        if PANDASCORE_API_KEY:
            cs2_upcoming = await fetch_cs2_upcoming_pandascore(session, PANDASCORE_API_KEY)
            log.info(f"CS2 upcoming: {cs2_upcoming} matches stored/updated from PandaScore")
        await asyncio.sleep(1)

        # CS2 completed scores — PandaScore (Odds API no longer supports cs2 key)
        if PANDASCORE_API_KEY:
            cs2_settled = await fetch_cs2_recent_results_pandascore(session, PANDASCORE_API_KEY)
            log.info(f"CS2 results: {cs2_settled} matches settled from PandaScore")

        # CS2 map-level data (PandaScore) — granular per-map H2H records
        if PANDASCORE_API_KEY:
            maps_stored = await fetch_cs2_maps_pandascore(session, PANDASCORE_API_KEY)
            log.info(f"CS2 maps: stored/updated {maps_stored} map records")
        else:
            log.info("CS2 maps: PANDASCORE_API_KEY not set — skipping map-level fetch")

        # ── Cricket (Cricsheet.org — internationals + franchise + women's) ────
        if not _has_sufficient_cricket_history():
            log.info("Cricket: insufficient history — downloading Cricsheet league archives…")
            all_cricket = []
            for code, url in CRICSHEET_LEAGUE_URLS.items():
                league_matches = await fetch_cricsheet_zip(session, url)
                all_cricket.extend(league_matches)
                log.info(f"Cricket bulk: {code} → {len(league_matches)} matches")
            store_cricket_history(all_cricket)
            log.info(f"Cricket bulk load: {len(all_cricket)} matches stored")
        else:
            # Incremental: refresh the in-season leagues to pick up recent results
            log.info("Cricket: refreshing recent results from Cricsheet…")
            recent = []
            for code in CRICSHEET_INCREMENTAL:
                recent.extend(await fetch_cricsheet_zip(session, CRICSHEET_LEAGUE_URLS[code]))
            store_cricket_history(recent)

        # Cricket upcoming odds
        for sport_key in SPORTS_CONFIG.get("cricket", []):
            events = await fetch_odds(session, sport_key)
            if events:
                store_odds_data(events, "cricket", sport_key=sport_key)
            await asyncio.sleep(1)

        # Cricket completed scores (settle finished cricket matches)
        for sport_key in SPORTS_CONFIG.get("cricket", []):
            await fetch_scores(session, sport_key, "cricket", days_from=7)
            await asyncio.sleep(0.5)

        # ── Golf (DataGolf historical + Odds API H2H odds) ───────────────────
        golf_stored = await fetch_golf_matchups_datagolf(session)
        if golf_stored:
            log.info(f"Golf: stored/updated {golf_stored} historical matchup records")

        await fetch_golf_odds(session)

    log.info("=== Data fetch complete ===")


if __name__ == "__main__":
    asyncio.run(run_fetch())
