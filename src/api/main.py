"""
FastAPI backend: exposes predictions, P&L stats, and model performance.
"""

import os
import json
import math
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, List
import psycopg2
import psycopg2.extras
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

log = logging.getLogger(__name__)
DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")

# Only allow dashboard and localhost origins
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:3001,http://dashboard:3000"
).split(",")

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Sports Betting Model API", version="1.0.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def get_db():
    conn = psycopg2.connect(DB_URL)
    conn.cursor_factory = psycopg2.extras.RealDictCursor
    return conn


# ── Root ───────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return RedirectResponse(url="/docs")


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
@limiter.limit("60/minute")
def health(request: Request):
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


# ── Predictions ────────────────────────────────────────────────────────────────

@app.get("/predictions")
@limiter.limit("30/minute")
def get_predictions(
    request: Request,
    sport: Optional[str] = None,
    confidence: Optional[str] = None,
    days: int = Query(default=3, ge=1, le=14),
    limit: int = Query(default=50, ge=1, le=200),
):
    conn = get_db()
    cur = conn.cursor()

    query = """
        SELECT p.*, m.home_team, m.away_team, m.player1, m.player2,
               m.match_date, m.league, m.status as match_status
        FROM predictions p
        JOIN matches m ON p.match_id = m.match_id
        WHERE p.created_at > NOW() - (%s * INTERVAL '1 day')
    """
    params = [days]

    if sport:
        query += " AND p.sport = %s"
        params.append(sport)
    if confidence:
        query += " AND p.confidence = %s"
        params.append(confidence.upper())

    query += " ORDER BY p.value_edge DESC LIMIT %s"
    params.append(limit)

    cur.execute(query, params)
    rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"predictions": rows, "count": len(rows)}


# ── P&L Stats ──────────────────────────────────────────────────────────────────

@app.get("/stats/pnl")
@limiter.limit("30/minute")
def get_pnl_stats(request: Request, days: int = Query(default=30, ge=1, le=365),
                  sport: Optional[str] = None, market: Optional[str] = None, league: Optional[str] = None):
    conn = get_db()
    cur = conn.cursor()

    # Build dynamic filter clauses
    need_match_join = bool(league)
    filter_clauses = ["b.created_at > NOW() - (%s * INTERVAL '1 day')"]
    filter_params = [days]
    if sport:
        filter_clauses.append("b.sport = %s")
        filter_params.append(sport)
    if market:
        filter_clauses.append("b.market = %s")
        filter_params.append(market)
    if league:
        filter_clauses.append("m.league = %s")
        filter_params.append(league)

    join_clause = "LEFT JOIN matches m ON b.match_id = m.match_id" if need_match_join else ""
    where = "WHERE " + " AND ".join(filter_clauses)

    # Overall stats
    cur.execute(f"""
        SELECT
            COUNT(*) as total_bets,
            SUM(CASE WHEN b.status = 'won' THEN 1 ELSE 0 END) as won,
            SUM(CASE WHEN b.status = 'lost' THEN 1 ELSE 0 END) as lost,
            SUM(CASE WHEN b.status = 'pending' THEN 1 ELSE 0 END) as pending,
            SUM(b.stake_units) as total_staked,
            COALESCE(SUM(b.pnl), 0) as total_pnl,
            CASE WHEN SUM(b.stake_units) > 0
                 THEN COALESCE(SUM(b.pnl), 0) / SUM(b.stake_units) * 100
                 ELSE 0 END as roi_pct
        FROM bets b {join_clause}
        {where}
    """, filter_params)
    overall = dict(cur.fetchone() or {})

    # Realistic take-home: apply the Betfair Expert Fee haircut to net positive P&L
    try:
        from src.strategy.value_engine import net_of_expert_fee, BETFAIR_EXPERT_FEE
        _gross = float(overall.get("total_pnl") or 0)
        _net = net_of_expert_fee(_gross)
        _staked = float(overall.get("total_staked") or 0)
        overall["net_pnl_after_expert_fee"] = round(_net, 4)
        overall["expert_fee_rate"] = BETFAIR_EXPERT_FEE
        overall["roi_after_fees_pct"] = round(_net / _staked * 100, 4) if _staked > 0 else 0
    except Exception:
        pass

    # Daily P&L for chart
    cur.execute(f"""
        SELECT
            DATE(b.created_at) as date,
            COUNT(*) as bets,
            SUM(b.stake_units) as staked,
            COALESCE(SUM(b.pnl), 0) as pnl
        FROM bets b {join_clause}
        {where}
        GROUP BY DATE(b.created_at)
        ORDER BY date ASC
    """, filter_params)
    daily = [dict(r) for r in cur.fetchall()]

    # Cumulative P&L
    cumulative = 0.0
    for d in daily:
        cumulative += float(d.get("pnl") or 0)
        d["cumulative_pnl"] = round(cumulative, 4)

    # By sport
    cur.execute(f"""
        SELECT b.sport,
            COUNT(*) as bets,
            SUM(CASE WHEN b.status = 'won' THEN 1 ELSE 0 END) as won,
            COALESCE(SUM(b.pnl), 0) as pnl,
            CASE WHEN SUM(b.stake_units) > 0
                 THEN COALESCE(SUM(b.pnl), 0) / SUM(b.stake_units) * 100
                 ELSE 0 END as roi_pct
        FROM bets b {join_clause}
        {where}
        GROUP BY b.sport
    """, filter_params)
    by_sport = [dict(r) for r in cur.fetchall()]

    # By confidence
    cur.execute(f"""
        SELECT b.*, p.confidence
        FROM bets b
        JOIN predictions p ON b.prediction_id = p.id
        {join_clause.replace("bets b", "").replace("b.match_id", "b.match_id")}
        {where.replace("b.created_at", "b.created_at")}
              AND p.confidence IS NOT NULL
    """, filter_params)
    bets_with_conf = cur.fetchall()

    conf_stats = {}
    for row in bets_with_conf:
        c = row["confidence"] or "UNKNOWN"
        if c not in conf_stats:
            conf_stats[c] = {"bets": 0, "won": 0, "pnl": 0.0, "staked": 0.0}
        conf_stats[c]["bets"] += 1
        if row["status"] == "won":
            conf_stats[c]["won"] += 1
        conf_stats[c]["pnl"] += float(row["pnl"] or 0)
        conf_stats[c]["staked"] += float(row["stake_units"] or 0)

    for c, s in conf_stats.items():
        s["win_rate"] = round(s["won"] / s["bets"] * 100, 1) if s["bets"] > 0 else 0
        s["roi_pct"] = round(s["pnl"] / s["staked"] * 100, 2) if s["staked"] > 0 else 0

    cur.close()
    conn.close()

    return {
        "overall": overall,
        "daily": daily,
        "by_sport": by_sport,
        "by_confidence": conf_stats,
    }


# ── Model Performance ───────────────────────────────────────────────────────────

@app.get("/stats/model")
@limiter.limit("20/minute")
def get_model_stats(request: Request):
    conn = get_db()
    cur = conn.cursor()

    # Latest run per sport with full split metrics + feature importance
    cur.execute("""
        SELECT DISTINCT ON (sport) sport, model_type, version, accuracy,
               logloss, roc_auc, calibration_score, training_samples, ran_at,
               split_metrics, feature_importance
        FROM model_runs
        ORDER BY sport, ran_at DESC
    """)
    latest_rows = cur.fetchall()
    latest = []
    for r in latest_rows:
        row = dict(r)
        # Parse top-10 feature importance for sparkline
        fi_raw = row.get("feature_importance") or {}
        if isinstance(fi_raw, str):
            try:
                fi_raw = json.loads(fi_raw)
            except Exception:
                fi_raw = {}
        row["top_features"] = [
            {"feature": k, "importance": round(float(v), 4)}
            for k, v in list(fi_raw.items())[:10]
        ]
        row.pop("feature_importance", None)
        latest.append(row)

    # Full run history per sport (for trend charts), last 20 runs each
    cur.execute("""
        SELECT sport, version, accuracy, logloss, roc_auc, calibration_score,
               training_samples, ran_at, split_metrics
        FROM model_runs
        ORDER BY sport, ran_at DESC
    """)
    all_rows = cur.fetchall()

    # Group by sport, keep last 20 each
    history_by_sport: dict = {}
    for r in all_rows:
        row = dict(r)
        s = row["sport"]
        history_by_sport.setdefault(s, [])
        if len(history_by_sport[s]) < 20:
            history_by_sport[s].append({
                "version":    row["version"],
                "ran_at":     row["ran_at"].isoformat() if row.get("ran_at") else None,
                "accuracy":   round(float(row["accuracy"] or 0), 4),
                "auc":        round(float(row["roc_auc"] or 0), 4),
                "logloss":    round(float(row["logloss"] or 0), 4),
                "cal_error":  round(float(row["calibration_score"] or 0), 4),
                "n_samples":  row["training_samples"],
                "split":      row["split_metrics"],
            })

    # Flat history for backwards-compatible accuracy chart (last 60 total)
    cur.execute("""
        SELECT sport, accuracy, logloss, roc_auc, ran_at
        FROM model_runs
        ORDER BY ran_at DESC
        LIMIT 60
    """)
    history = [dict(r) for r in cur.fetchall()]

    cur.close()
    conn.close()
    return {"latest": latest, "history": history, "history_by_sport": history_by_sport}


# ── Today's Value Bets ─────────────────────────────────────────────────────────

@app.get("/bets/today")
@limiter.limit("30/minute")
def get_todays_bets(request: Request):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT p.*, m.home_team, m.away_team, m.player1, m.player2,
               m.match_date, m.league
        FROM predictions p
        JOIN matches m ON p.match_id = m.match_id
        WHERE DATE(p.created_at) = CURRENT_DATE
          AND p.confidence IN ('HIGH', 'MEDIUM', 'LOW')
        ORDER BY p.value_edge DESC
    """)
    bets = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()

    return {"bets": bets, "count": len(bets), "date": str(date.today())}


# ── Settle Bets ────────────────────────────────────────────────────────────────

class SettleRequest(BaseModel):
    bet_id: int
    result: str  # "won" or "lost"


@app.post("/bets/settle")
@limiter.limit("20/minute")
def settle_bet(request: Request, req: SettleRequest):
    if req.result not in ("won", "lost"):
        raise HTTPException(400, "result must be 'won' or 'lost'")

    conn = get_db()
    cur = conn.cursor()

    cur.execute("SELECT * FROM bets WHERE id = %s", (req.bet_id,))
    bet = cur.fetchone()
    if not bet:
        raise HTTPException(404, "Bet not found")

    if req.result == "won":
        pnl = float(bet["stake_units"]) * (float(bet["odds"]) - 1)
    else:
        pnl = -float(bet["stake_units"])

    cur.execute("""
        UPDATE bets SET status = %s, pnl = %s, settled_at = NOW()
        WHERE id = %s
    """, (req.result, pnl, req.bet_id))
    conn.commit()
    cur.close()
    conn.close()

    return {"bet_id": req.bet_id, "status": req.result, "pnl": pnl}


# ── Paper Trading ──────────────────────────────────────────────────────────────

@app.get("/paper/bankroll")
@limiter.limit("30/minute")
def get_bankroll(request: Request):
    """Get current paper trading bankroll state."""
    conn = get_db()
    from src.execution.paper_trader import get_bankroll_state
    state = get_bankroll_state(conn)
    conn.close()
    return state


@app.post("/paper/run-placement")
@limiter.limit("5/minute")
def trigger_placement(request: Request):
    """Manually trigger a paper bet placement run."""
    from src.execution.paper_trader import run_auto_place
    placed = run_auto_place()
    return {"placed": placed, "timestamp": datetime.now().isoformat()}


@app.post("/paper/run-settlement")
@limiter.limit("5/minute")
def trigger_settlement(request: Request):
    """Manually trigger settlement of completed bets."""
    from src.execution.paper_trader import run_auto_settle
    stats = run_auto_settle()
    return {**stats, "timestamp": datetime.now().isoformat()}


@app.get("/paper/log")
@limiter.limit("30/minute")
def get_trading_log(request: Request, limit: int = Query(default=100, ge=1, le=500)):
    """Get the full paper trading action log."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT l.*, b.selection, b.sport, b.odds, b.stake_units, b.status
        FROM paper_trading_log l
        LEFT JOIN bets b ON l.bet_id = b.id
        ORDER BY l.created_at DESC
        LIMIT %s
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"log": rows, "count": len(rows)}


@app.get("/paper/open-bets")
@limiter.limit("30/minute")
def get_open_bets(request: Request):
    """Get all currently open paper bets."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT b.*, m.home_team, m.away_team, m.player1, m.player2,
               m.match_date, m.league, m.status as match_status,
               p.value_edge, p.predicted_prob, p.confidence
        FROM bets b
        JOIN matches m ON b.match_id = m.match_id
        LEFT JOIN predictions p ON b.prediction_id = p.id
        WHERE b.status = 'pending'
        ORDER BY b.created_at DESC
    """)
    bets = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"open_bets": bets, "count": len(bets)}



@app.get("/paper/bets")
@limiter.limit("30/minute")
def get_all_bets(request: Request, status: Optional[str] = None, days: int = 90):
    """All bets with full match details for the bets ledger."""
    conn = get_db()
    cur = conn.cursor()
    conditions = [f"b.created_at > NOW() - INTERVAL \'{days} days\'"]
    if status in ("pending", "won", "lost"):
        conditions.append(f"b.status = \'{status}\'")
    where = " AND ".join(conditions)
    cur.execute(f"""
        SELECT
            b.id, b.sport, b.market, b.selection, b.stake_units, b.odds,
            b.status, b.pnl, b.created_at AS placed_at, b.settled_at,
            b.closing_odds, b.clv_pct,
            m.home_team, m.away_team, m.player1, m.player2,
            m.match_date, m.league,
            p.value_edge, p.predicted_prob, p.confidence
        FROM bets b
        JOIN matches m ON b.match_id = m.match_id
        LEFT JOIN predictions p ON b.prediction_id = p.id
        WHERE {where}
        ORDER BY b.created_at DESC
        LIMIT 500
    """)
    bets = [dict(r) for r in cur.fetchall()]
    for bet in bets:
        p1 = bet.get("player1") or bet.get("home_team") or ""
        p2 = bet.get("player2") or bet.get("away_team") or ""
        bet["match_label"] = f"{p1} v {p2}" if p1 and p2 else (p1 or p2 or "Unknown")
    cur.close()
    conn.close()
    return {"bets": bets, "count": len(bets)}

@app.post("/paper/reset")
@limiter.limit("5/minute")
def reset_paper_trading(request: Request):
    """
    Reset paper trading: wipe bets, predictions, log, and daily_performance.
    Bankroll auto-computes back to starting_bankroll once bets are cleared.
    """
    conn = get_db()
    cur = conn.cursor()
    # Delete in FK dependency order
    cur.execute("DELETE FROM paper_trading_log")
    cur.execute("DELETE FROM bets")
    cur.execute("DELETE FROM predictions")
    cur.execute("DELETE FROM daily_performance")
    conn.commit()
    cur.close()
    conn.close()
    log.info("Paper trading state reset by user")
    return {"status": "reset", "message": "Paper trading cleared. Bankroll restored to starting value."}


@app.get("/backtest/summary")
@limiter.limit("10/minute")
def get_backtest_summary(request: Request):
    """
    Read the 1-year backtest CSV and return per-market summary with
    statistical significance metrics.
    """
    import pandas as pd

    CSV_PATHS = [
        Path("/app/data/backtest_1y.csv"),
        Path("/app/data/backtest_3m.csv"),
        Path("/app/data/backtest_6m.csv"),
    ]

    results = {}
    for csv_path in CSV_PATHS:
        key = csv_path.stem  # e.g. "backtest_1y"
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if df.empty:
            continue

        def _sig(sub):
            n = len(sub)
            if n == 0:
                return {}
            wins = int(sub["won"].sum())
            wr = wins / n
            staked = float(sub["stake_eur"].sum())
            pnl = float(sub["pnl"].sum())
            roi = pnl / staked * 100 if staked > 0 else 0.0
            avg_odds = float(sub["odds"].mean())
            p0 = 1.0 / avg_odds if avg_odds > 0 else 0.5
            se = math.sqrt(max(p0 * (1 - p0) / n, 1e-12))
            z = (wr - p0) / se
            p_val = math.erfc(z / math.sqrt(2)) / 2
            effect = wr - p0
            if effect > 1e-4:
                n_need = int(math.ceil(((1.645 + 0.842) /
                                        (effect / math.sqrt(p0 * (1 - p0)))) ** 2))
            else:
                n_need = 9999
            return {
                "n": n, "wins": wins,
                "win_rate": round(wr * 100, 1),
                "break_even_rate": round(p0 * 100, 1),
                "roi": round(roi, 1),
                "avg_odds": round(avg_odds, 3),
                "z": round(z, 2),
                "p_value": round(p_val, 4),
                "n_needed": min(n_need, 9999),
                "significant": p_val < 0.05,
                "pnl": round(pnl, 2),
                "staked": round(staked, 2),
            }

        markets = {
            "soccer_h2h": "h2h",
            "soccer_ou": "ou25",
            "soccer_btts": "btts",
            "tennis": "tennis_h2h",
            "cs2": "cs2_h2h",
        }
        by_market = {}
        for label, mkt in markets.items():
            sub = df[df["market"] == mkt] if "market" in df.columns else pd.DataFrame()
            if len(sub):
                entry = _sig(sub)
                entry["biased"] = False  # all markets now properly debiased
                entry["bias_note"] = ("Model trained on augmented 50/50 data; "
                                      "backtest rows debiased via player-perspective flip"
                                      if label == "tennis" else "")
                by_market[label] = entry

        # All markets are unbiased after debiasing
        unbiased = df[df["market"].isin(["h2h", "ou25", "tennis_h2h", "cs2_h2h"])] \
            if "market" in df.columns else df

        # Bankroll curve (monthly)
        curve = []
        if "date" in df.columns and "bankroll" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            monthly = df.dropna(subset=["date"]).copy()
            monthly["month"] = monthly["date"].dt.to_period("M").astype(str)
            for month, grp in monthly.groupby("month"):
                curve.append({
                    "month": month,
                    "bankroll": round(float(grp["bankroll"].iloc[-1]), 2),
                    "pnl": round(float(grp["pnl"].sum()), 2),
                    "bets": len(grp),
                })

        final_bankroll = float(df["bankroll"].iloc[-1]) if "bankroll" in df.columns else 100.0
        results[key] = {
            "window": key.replace("backtest_", "").replace("_", " ").upper(),
            "total_bets": len(df),
            "final_bankroll": round(final_bankroll, 2),
            "yield_pct": round((final_bankroll - 100) / 100 * 100, 1),
            "overall": _sig(df),
            "unbiased": _sig(unbiased),
            "by_market": by_market,
            "curve": curve,
        }

    return results


@app.get("/stats/live-calibration")
@limiter.limit("20/minute")
def live_calibration(request: Request):
    """
    Calibration of live predictions vs actual settled bet outcomes.
    Groups settled bets by predicted probability bucket and shows real win rate.
    This is the ground truth check: does a 65% prediction actually win 65% of the time?
    """
    conn = get_db()
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT
                (ROUND(p.predicted_prob::numeric * 20) / 20)::float AS prob_bucket,
                p.sport,
                COUNT(*) AS n,
                SUM(CASE WHEN b.pnl > 0 THEN 1 ELSE 0 END) AS wins
            FROM predictions p
            JOIN bets b ON b.match_id = p.match_id
                       AND LOWER(b.selection) = LOWER(p.selection)
            WHERE b.status = 'settled'
              AND p.predicted_prob IS NOT NULL
            GROUP BY prob_bucket, p.sport
            ORDER BY prob_bucket
        """)
        rows = cur.fetchall()
    finally:
        cur.close()
        conn.close()

    # Aggregate across sports + per-sport breakdown
    totals: dict = {}
    by_sport: dict = {}
    for r in rows:
        bucket = round(float(r["prob_bucket"]), 2)
        n = int(r["n"])
        wins = int(r["wins"])
        sport = r["sport"]

        # Overall
        if bucket not in totals:
            totals[bucket] = {"n": 0, "wins": 0}
        totals[bucket]["n"] += n
        totals[bucket]["wins"] += wins

        # Per-sport
        by_sport.setdefault(sport, {})
        if bucket not in by_sport[sport]:
            by_sport[sport][bucket] = {"n": 0, "wins": 0}
        by_sport[sport][bucket]["n"] += n
        by_sport[sport][bucket]["wins"] += wins

    def _build_curve(d: dict) -> list:
        return [
            {
                "prob_bucket": b,
                "n": v["n"],
                "wins": v["wins"],
                "actual_win_rate": round(v["wins"] / v["n"], 4) if v["n"] > 0 else None,
            }
            for b, v in sorted(d.items())
        ]

    return {
        "overall": _build_curve(totals),
        "by_sport": {s: _build_curve(d) for s, d in by_sport.items()},
        "total_settled": sum(v["n"] for v in totals.values()),
    }


@app.get("/paper/config")
@limiter.limit("20/minute")
def get_config(request: Request):
    """Get current paper trading configuration."""
    from src.execution.paper_trader import (
        STARTING_BANKROLL, MAX_DAILY_EXPOSURE, MAX_OPEN_BETS,
        MAX_SINGLE_STAKE_PCT, MIN_SINGLE_STAKE_PCT,
        KELLY_FRACTION, MIN_CONFIDENCE, ODDS_SLIP_TOLERANCE
    )
    return {
        "starting_bankroll": STARTING_BANKROLL,
        "max_daily_exposure_pct": MAX_DAILY_EXPOSURE,
        "max_open_bets": MAX_OPEN_BETS,
        "max_single_stake_pct": MAX_SINGLE_STAKE_PCT,
        "min_single_stake_pct": MIN_SINGLE_STAKE_PCT,
        "kelly_fraction": KELLY_FRACTION,
        "min_confidence": list(MIN_CONFIDENCE),
        "odds_slip_tolerance": ODDS_SLIP_TOLERANCE,
    }


# ── Live Trading Endpoints ────────────────────────────────────────────────────

LIVE_ENABLED = os.getenv("LIVE_TRADING_ENABLED", "false").lower() == "true"


@app.get("/live/status")
@limiter.limit("30/minute")
def live_status(request: Request):
    """Live trading status: enabled flag, account balance, open orders count."""
    result = {
        "enabled": LIVE_ENABLED,
        "starting_bankroll_gbp": float(os.getenv("LIVE_BANKROLL_GBP", "200")),
        "max_stake_gbp": float(os.getenv("LIVE_MAX_STAKE_GBP", "5")),
        "account_balance_gbp": None,
        "open_bets": 0,
        "total_pnl_gbp": 0.0,
    }

    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("SELECT count(*) as c FROM live_bets WHERE status='pending'")
        result["open_bets"] = cur.fetchone()["c"]
        cur.execute("SELECT COALESCE(SUM(pnl_gbp),0) as p FROM live_bets WHERE status IN ('won','lost')")
        result["total_pnl_gbp"] = float(cur.fetchone()["p"])
    finally:
        conn.close()

    if LIVE_ENABLED:
        try:
            from src.execution.betfair_client import get_client
            result["account_balance_gbp"] = get_client().get_account_balance()
        except Exception as e:
            result["account_balance_error"] = str(e)

    return result


@app.get("/live/bets")
@limiter.limit("30/minute")
def live_bets_endpoint(request: Request, status: str = "all"):
    """Return live bets. Filter by status: pending / won / lost / all."""
    conn = get_db()
    try:
        cur = conn.cursor()
        where = "" if status == "all" else "WHERE lb.status = %s"
        params = () if status == "all" else (status,)
        cur.execute(f"""
            SELECT lb.*, m.player1, m.player2, m.match_date, m.league
            FROM live_bets lb
            LEFT JOIN matches m ON m.match_id = lb.match_id
            {where}
            ORDER BY lb.created_at DESC
            LIMIT 100
        """, params)
        rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()
    return {"bets": rows}


@app.get("/live/pnl")
@limiter.limit("30/minute")
def live_pnl(request: Request):
    """Live trading P&L summary in GBP."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT
                count(*) FILTER (WHERE status IN ('won','lost','pending')) as total_bets,
                count(*) FILTER (WHERE status='won') as won,
                count(*) FILTER (WHERE status='lost') as lost,
                count(*) FILTER (WHERE status='pending') as pending,
                COALESCE(SUM(matched_stake_gbp) FILTER (WHERE status IN ('won','lost')), 0) as total_staked,
                COALESCE(SUM(pnl_gbp) FILTER (WHERE status IN ('won','lost')), 0) as total_pnl
            FROM live_bets
        """)
        row = dict(cur.fetchone())
    finally:
        conn.close()

    starting = float(os.getenv("LIVE_BANKROLL_GBP", "200"))
    staked = float(row["total_staked"])
    pnl = float(row["total_pnl"])
    row["roi_pct"] = round((pnl / staked * 100) if staked > 0 else 0.0, 2)
    row["current_bankroll_gbp"] = round(starting + pnl, 2)
    row["starting_bankroll_gbp"] = starting
    return row


@app.post("/live/settle-now")
@limiter.limit("5/minute")
def live_settle_now(request: Request):
    """Manually trigger live bet settlement."""
    if not LIVE_ENABLED:
        return {"status": "skipped", "reason": "LIVE_TRADING_ENABLED=false"}
    from src.execution.live_trader import settle_live_bets
    result = settle_live_bets()
    return {"status": "ok", **result}


@app.get("/trading/status")
@limiter.limit("30/minute")
def trading_status(request: Request):
    """Active trading session status and summary stats."""
    from src.trading.trader import get_active_session, TRADE_ENABLED
    session = get_active_session()
    active = session is not None
    result = {
        "enabled": TRADE_ENABLED,
        "active": active,
        "session_id": session.session_id if session else None,
        "open_positions": 0,
        "trade_count": 0,
        "locked_pnl_gbp": 0.0,
        "started_at": session.started_at.isoformat() if session else None,
    }
    if session:
        result["open_positions"] = len(session.positions)
        result["trade_count"] = session.trade_count
        result["locked_pnl_gbp"] = round(session.total_locked_pnl, 4)
    return result


@app.get("/trading/positions")
@limiter.limit("30/minute")
def trading_positions(request: Request):
    """Open positions in the current trading session."""
    from src.trading.trader import get_active_session
    session = get_active_session()
    if not session:
        return {"positions": [], "count": 0}

    positions = []
    for pos_key, pos in session.positions.items():
        positions.append({
            "market_id": pos.market_id,
            "selection_id": pos.selection_id,
            "selection_name": pos.selection_name,
            "sport": pos.sport,
            "entry_side": pos.entry_side,
            "entry_price": pos.entry_price,
            "entry_stake_gbp": pos.entry_stake,
            "wom_ratio": round(pos.wom_ratio, 3),
            "wom_confidence": pos.wom_confidence,
            "status": pos.status,
            "created_at": pos.created_at.isoformat(),
        })
    return {"positions": positions, "count": len(positions)}


@app.get("/trading/trades")
@limiter.limit("30/minute")
def trading_trades(
    request: Request,
    days: int = Query(default=7, ge=1, le=90),
    limit: int = Query(default=100, ge=1, le=500),
):
    """Recently completed trades."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM trades
        WHERE created_at > NOW() - (%s * INTERVAL '1 day')
        ORDER BY created_at DESC
        LIMIT %s
    """, (days, limit))
    rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"trades": rows, "count": len(rows)}


@app.get("/trading/summary")
@limiter.limit("20/minute")
def trading_summary(request: Request, days: int = Query(default=30, ge=1, le=365)):
    """Aggregated trading P&L and performance by outcome and sport."""
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT
            COUNT(*) as total_trades,
            COUNT(*) FILTER (WHERE outcome = 'greened') as greened,
            COUNT(*) FILTER (WHERE outcome = 'stopped') as stopped,
            COALESCE(SUM(locked_pnl_gbp), 0) as total_pnl,
            COALESCE(SUM(locked_pnl_gbp) FILTER (WHERE outcome='greened'), 0) as green_pnl,
            COALESCE(SUM(locked_pnl_gbp) FILTER (WHERE outcome='stopped'), 0) as stop_pnl,
            COALESCE(AVG(locked_pnl_gbp) FILTER (WHERE outcome='greened'), 0) as avg_green,
            COALESCE(SUM(entry_stake_gbp), 0) as total_staked
        FROM trades
        WHERE created_at > NOW() - (%s * INTERVAL '1 day')
          AND outcome IS NOT NULL
    """, (days,))
    overall = dict(cur.fetchone() or {})

    cur.execute("""
        SELECT sport,
            COUNT(*) as trades,
            COALESCE(SUM(locked_pnl_gbp), 0) as pnl,
            COUNT(*) FILTER (WHERE outcome='greened') as greened
        FROM trades
        WHERE created_at > NOW() - (%s * INTERVAL '1 day')
        GROUP BY sport
    """, (days,))
    by_sport = [dict(r) for r in cur.fetchall()]

    cur.execute("""
        SELECT session_id, started_at, ended_at, total_trades, total_pnl_gbp, status
        FROM trading_sessions
        ORDER BY started_at DESC
        LIMIT 10
    """)
    sessions = [dict(r) for r in cur.fetchall()]

    cur.close()
    conn.close()
    return {"overall": overall, "by_sport": by_sport, "sessions": sessions}


@app.post("/trading/stop")
@limiter.limit("5/minute")
def trading_stop(request: Request):
    """Stop the active trading session and close all positions."""
    from src.trading.trader import stop_trading_session
    stop_trading_session()
    return {"status": "stop_signal_sent"}




# ── CLV Stats ──────────────────────────────────────────────────────────────────

@app.get("/stats/clv")
@limiter.limit("20/minute")
def get_clv_stats(request: Request, days: int = Query(default=30, ge=1, le=365),
                  sport: Optional[str] = None, market: Optional[str] = None, league: Optional[str] = None):
    """
    Closing Line Value stats: overall + per-sport avg CLV, trend, and recent bets.
    Only includes settled bets that have closing_odds recorded.
    """
    conn = get_db()
    cur = conn.cursor()

    # Build dynamic filter clauses
    need_match_join = bool(league)
    clv_clauses = [
        "b.status IN ('won', 'lost')",
        "b.clv_pct IS NOT NULL",
        "b.created_at > NOW() - (%s * INTERVAL '1 day')"
    ]
    clv_params = [days]
    if sport:
        clv_clauses.append("b.sport = %s")
        clv_params.append(sport)
    if market:
        clv_clauses.append("b.market = %s")
        clv_params.append(market)
    if league:
        clv_clauses.append("m.league = %s")
        clv_params.append(league)

    join_clause = "LEFT JOIN matches m ON b.match_id = m.match_id" if need_match_join else ""
    clv_where = "WHERE " + " AND ".join(clv_clauses)

    # For settled_at queries replace created_at filter with settled_at
    settled_clauses = [c.replace("b.created_at", "b.settled_at") for c in clv_clauses]
    settled_where = "WHERE " + " AND ".join(settled_clauses)

    # Overall summary
    cur.execute(f"""
        SELECT
            COUNT(*) as total_with_clv,
            ROUND(AVG(b.clv_pct)::numeric, 2) as avg_clv,
            COUNT(*) FILTER (WHERE b.clv_pct > 0) as positive_clv,
            COUNT(*) FILTER (WHERE b.clv_pct <= 0) as negative_clv,
            ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY b.clv_pct)::numeric, 2) as median_clv
        FROM bets b {join_clause}
        {clv_where}
    """, clv_params)
    overall = dict(cur.fetchone() or {})

    # Per-sport CLV
    cur.execute(f"""
        SELECT b.sport,
            COUNT(*) as n,
            ROUND(AVG(b.clv_pct)::numeric, 2) as avg_clv,
            COUNT(*) FILTER (WHERE b.clv_pct > 0) as positive_n
        FROM bets b {join_clause}
        {clv_where}
        GROUP BY b.sport
        ORDER BY avg_clv DESC
    """, clv_params)
    by_sport = [dict(r) for r in cur.fetchall()]

    # Daily rolling CLV
    cur.execute(f"""
        SELECT DATE(b.settled_at) as date,
               ROUND(AVG(b.clv_pct)::numeric, 2) as avg_clv,
               COUNT(*) as n
        FROM bets b {join_clause}
        {settled_where}
        GROUP BY DATE(b.settled_at)
        ORDER BY date ASC
    """, clv_params)
    daily = [dict(r) for r in cur.fetchall()]

    # Recent settled bets with CLV
    cur.execute(f"""
        SELECT b.id, b.sport, b.selection, b.odds, b.closing_odds, b.clv_pct,
               b.stake_units, b.pnl, b.status, b.settled_at, b.market,
               p.confidence, p.value_edge
        FROM bets b
        LEFT JOIN predictions p ON b.prediction_id = p.id
        {join_clause.replace("bets b", "")}
        {clv_where.replace("b.created_at", "b.settled_at")}
        ORDER BY b.settled_at DESC
        LIMIT 50
    """, clv_params)
    recent = [dict(r) for r in cur.fetchall()]

    cur.close()
    conn.close()

    pct_positive = None
    if overall.get("total_with_clv"):
        pct_positive = round(
            int(overall["positive_clv"] or 0) / int(overall["total_with_clv"]) * 100, 1
        )

    return {
        "overall": {**overall, "pct_positive_clv": pct_positive},
        "by_sport": by_sport,
        "daily": daily,
        "recent": recent,
        "days": days,
    }


# ── P&L by market ──────────────────────────────────────────────────────────────

@app.get("/stats/pnl/by-market")
@limiter.limit("20/minute")
def get_pnl_by_market(request: Request, days: int = Query(default=30, ge=1, le=365),
                      sport: Optional[str] = None, league: Optional[str] = None):
    """P&L breakdown by market type (h2h, ou25, btts, etc.)"""
    conn = get_db()
    cur = conn.cursor()

    need_match_join = bool(league)
    bm_clauses = [
        "b.status IN ('won', 'lost')",
        "b.created_at > NOW() - (%s * INTERVAL '1 day')"
    ]
    bm_params = [days]
    if sport:
        bm_clauses.append("b.sport = %s")
        bm_params.append(sport)
    if league:
        bm_clauses.append("m.league = %s")
        bm_params.append(league)

    join_clause = "LEFT JOIN matches m ON b.match_id = m.match_id" if need_match_join else ""
    bm_where = "WHERE " + " AND ".join(bm_clauses)

    cur.execute(f"""
        SELECT b.market,
            b.sport,
            COUNT(*) as bets,
            SUM(CASE WHEN b.status = 'won' THEN 1 ELSE 0 END) as won,
            COALESCE(SUM(b.pnl), 0) as pnl,
            COALESCE(SUM(b.stake_units), 0) as staked,
            CASE WHEN SUM(b.stake_units) > 0
                 THEN COALESCE(SUM(b.pnl), 0) / SUM(b.stake_units) * 100
                 ELSE 0 END as roi_pct,
            ROUND(AVG(b.clv_pct)::numeric, 2) as avg_clv
        FROM bets b {join_clause}
        {bm_where}
        GROUP BY b.market, b.sport
        ORDER BY pnl DESC
    """, bm_params)
    rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"by_market": rows}



# ── Filter Options ─────────────────────────────────────────────────────────────

@app.get("/stats/filters")
@limiter.limit("30/minute")
def get_filter_options(request: Request):
    """Returns available filter values from current bet data."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT sport FROM bets WHERE sport IS NOT NULL ORDER BY sport")
    sports = [r['sport'] for r in cur.fetchall()]
    cur.execute("SELECT DISTINCT market FROM bets WHERE market IS NOT NULL ORDER BY market")
    markets = [r['market'] for r in cur.fetchall()]
    cur.execute("""
        SELECT DISTINCT m.league
        FROM bets b
        JOIN matches m ON b.match_id = m.match_id
        WHERE m.league IS NOT NULL
        ORDER BY m.league
    """)
    leagues = [r['league'] for r in cur.fetchall()]
    cur.close()
    conn.close()
    return {"sports": sports, "markets": markets, "leagues": leagues}

@app.post("/live/cancel/{bet_id}")
@limiter.limit("10/minute")
def live_cancel_bet(request: Request, bet_id: str):
    """Cancel an unmatched Betfair order by bet_id."""
    if not LIVE_ENABLED:
        return {"status": "skipped", "reason": "LIVE_TRADING_ENABLED=false"}

    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT betfair_market_id FROM live_bets WHERE betfair_bet_id=%s AND status='pending'",
            (bet_id,)
        )
        row = cur.fetchone()
        if not row:
            return {"status": "not_found"}
        market_id = row["betfair_market_id"]
    finally:
        conn.close()

    from src.execution.betfair_client import get_client
    success = get_client().cancel_order(market_id, bet_id)
    if success:
        conn = get_db()
        try:
            cur = conn.cursor()
            cur.execute(
                "UPDATE live_bets SET status='cancelled' WHERE betfair_bet_id=%s",
                (bet_id,)
            )
            conn.commit()
        finally:
            conn.close()
    return {"status": "cancelled" if success else "failed"}


