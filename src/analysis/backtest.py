"""
Walk-forward P&L backtest: Jan 1 – Apr 3, 2026
Starting bankroll: €100

Method:
  1. Download FDUK 2025/26 season CSVs → extract Pinnacle closing odds
  2. Build features in ONE PASS over full history + backtest matches
     (ELO is warm from pre-2026 history; no leakage — features computed
      before each match is appended, identical to live inference)
  3. Load trained soccer model (trained on ≤60% of data, ending ~late 2021)
  4. Apply value betting: edge > 4%, fractional Kelly, bankroll tracking

No data leakage: Jan–Apr 2026 matches are entirely in the model's hold-out period.
"""

import io
import csv
import logging
import sys
import os
from pathlib import Path
from datetime import datetime, date, timedelta

import requests
import numpy as np
import pandas as pd
import psycopg2

sys.path.insert(0, "/app")

from src.models.trainer import BettingModel
from src.models.features import build_soccer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")

# ── Constants ──────────────────────────────────────────────────────────────────
STARTING_BANKROLL = 100.0
MIN_VALUE_EDGE    = 0.04
MAX_VALUE_EDGE    = 0.08   # matches value_engine — 4-8% edge is profitable, 8%+ is noise
KELLY_FRACTION    = 0.25
MAX_STAKE_PCT     = 0.03
MIN_STAKE_PCT     = 0.005
MIN_ODDS          = 1.5
MAX_ODDS          = 6.0    # matches value_engine
MIN_PROB          = 0.65   # matches value_engine — well-calibrated above 0.65
SHARP_BOOKS       = {"pinnacle", "betfair_ex_eu", "matchbook"}

BACKTEST_START = date(2026, 1, 1)
BACKTEST_END   = date(2026, 4, 3)

FDUK_BASE = "https://www.football-data.co.uk/mmz4281"
FDUK_LEAGUES = {
    "E0":  "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1":  "soccer_germany_bundesliga",
    "I1":  "soccer_italy_serie_a",
    "F1":  "soccer_france_ligue_one",
}
RESULT_MAP = {"H": 2, "D": 1, "A": 0}


def implied_prob(odds: float) -> float:
    return 1.0 / odds if odds > 0 else 0.0


def remove_vig(probs: list) -> list:
    total = sum(probs)
    return [p / total for p in probs] if total > 0 else probs


def kelly_stake(prob: float, odds: float) -> float:
    b = odds - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - prob
    kelly = KELLY_FRACTION * (b * prob - q) / b
    return max(0.0, min(kelly, MAX_STAKE_PCT))


def confidence_label(edge: float, kelly: float) -> str:
    if edge >= 0.12 and kelly >= 0.02:
        return "HIGH"
    elif edge >= 0.07 and kelly >= 0.01:
        return "MEDIUM"
    elif edge >= MIN_VALUE_EDGE:
        return "LOW"
    return "NONE"


# ── Step 1: Download FDUK 2025/26 odds data ────────────────────────────────────

def fetch_fduk_season(season: str = "2526") -> pd.DataFrame:
    """Download FDUK season CSVs. Returns all matches regardless of date."""
    rows = []
    for div, league in FDUK_LEAGUES.items():
        url = f"{FDUK_BASE}/{season}/{div}.csv"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            text = resp.content.decode("latin-1")
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                date_str = row.get("Date", "").strip()
                ftr      = row.get("FTR",  "").strip()
                home     = row.get("HomeTeam", "").strip()
                away     = row.get("AwayTeam", "").strip()
                fthg     = row.get("FTHG", "").strip()
                ftag     = row.get("FTAG", "").strip()

                if not all([date_str, home, away]):
                    continue

                try:
                    match_date = datetime.strptime(date_str, "%d/%m/%Y").date()
                except ValueError:
                    try:
                        match_date = datetime.strptime(date_str, "%d/%m/%y").date()
                    except ValueError:
                        continue

                # Parse Pinnacle closing odds (best proxy for true probability)
                def _f(k): return float(row.get(k, "0") or "0") or None
                psch = _f("PSCH") or _f("PSH") or _f("B365H")
                pscd = _f("PSCD") or _f("PSD") or _f("B365D")
                psca = _f("PSCA") or _f("PSA") or _f("B365A")

                rows.append({
                    "div":          div,
                    "league":       league,
                    "match_date":   pd.Timestamp(match_date),
                    "home_fduk":    home,
                    "away_fduk":    away,
                    "home_score":   int(fthg) if fthg.isdigit() else None,
                    "away_score":   int(ftag) if ftag.isdigit() else None,
                    "ftr":          ftr if ftr in RESULT_MAP else None,
                    "odds_home":    psch,
                    "odds_draw":    pscd,
                    "odds_away":    psca,
                })
        except Exception as e:
            log.warning(f"Failed to fetch {div}: {e}")

    df = pd.DataFrame(rows)
    log.info(f"Downloaded {len(df)} FDUK matches for season {season}")
    return df


# ── Step 2: Load DB match history ─────────────────────────────────────────────

def load_soccer_history() -> pd.DataFrame:
    conn = psycopg2.connect(DB_URL)
    cur  = conn.cursor()
    cur.execute("""
        SELECT match_id, home_team, away_team, league, match_date, home_score, away_score,
               home_shots_on_target, away_shots_on_target
        FROM matches
        WHERE sport='soccer' AND status='finished'
          AND home_score IS NOT NULL AND away_score IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    df = pd.DataFrame(rows, columns=["match_id","home_team","away_team",
                                     "league","match_date","home_score","away_score",
                                     "home_shots_on_target","away_shots_on_target"])
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True).dt.tz_localize(None)
    log.info(f"Loaded {len(df)} finished soccer matches from DB")
    return df


# ── Step 3: Match FDUK team names to DB canonical names ───────────────────────

def build_name_index(hist: pd.DataFrame) -> dict:
    """Build index: (date_str, fduk_short_name) -> canonical DB team name."""
    idx = {}
    for _, row in hist.iterrows():
        d = row["match_date"].date()
        for name in [row["home_team"], row["away_team"]]:
            # Map first significant word -> canonical name
            words = [w for w in name.split() if len(w) >= 4]
            for w in words:
                key = w.lower()
                idx.setdefault(key, name)
    return idx


def resolve_team(fduk_name: str, name_idx: dict) -> str:
    """Find best canonical name for a FDUK short team name."""
    words = [w for w in fduk_name.split() if len(w) >= 4] or fduk_name.split()[:1]
    for word in sorted(words, key=len, reverse=True):
        if word.lower() in name_idx:
            return name_idx[word.lower()]
    return fduk_name  # fallback: use FDUK name as-is


# ── Step 4: Build features in one pass ────────────────────────────────────────

def build_all_features(hist: pd.DataFrame, fduk: pd.DataFrame) -> pd.DataFrame:
    """
    Combine historical matches with backtest matches, build features in ONE pass.
    For backtest matches, features are computed using only prior matches (no leakage).
    """
    name_idx = build_name_index(hist)

    # Create a combined DF with canonical team names
    backtest_rows = []
    for _, row in fduk.iterrows():
        if row["home_score"] is None or row["away_score"] is None:
            continue
        if row["ftr"] is None:
            continue
        backtest_rows.append({
            "match_id":              f"bt_{row['home_fduk']}_{row['away_fduk']}_{row['match_date'].date()}",
            "home_team":             resolve_team(row["home_fduk"], name_idx),
            "away_team":             resolve_team(row["away_fduk"], name_idx),
            "league":                row["league"],
            "match_date":            row["match_date"],
            "home_score":            row["home_score"],
            "away_score":            row["away_score"],
            "home_shots_on_target":  None,
            "away_shots_on_target":  None,
            "_is_backtest":          True,
        })

    bt_df = pd.DataFrame(backtest_rows)
    if bt_df.empty:
        log.warning("No backtest matches with complete data")
        return pd.DataFrame(), pd.DataFrame()

    hist_marked = hist.copy()
    hist_marked["_is_backtest"] = False

    # Combine and sort by date
    combined = pd.concat([hist_marked, bt_df], ignore_index=True)
    combined = combined.sort_values("match_date").reset_index(drop=True)

    log.info(f"Building features for {len(combined)} matches ({len(bt_df)} backtest)…")
    feats = build_soccer_features(combined)

    # Add the _is_backtest flag to features by match_id
    bt_ids = set(bt_df["match_id"].tolist())
    feats["_is_backtest"] = feats["match_id"].isin(bt_ids)

    # Merge odds back onto backtest features
    odds_map = {
        f"bt_{row['home_fduk']}_{row['away_fduk']}_{row['match_date'].date()}": {
            "odds_home": row["odds_home"],
            "odds_draw": row["odds_draw"],
            "odds_away": row["odds_away"],
            "ftr":       row["ftr"],
            "home_fduk": row["home_fduk"],
            "away_fduk": row["away_fduk"],
            "match_date_d": row["match_date"].date(),
            "league_name": row["div"],
        }
        for _, row in fduk.iterrows()
        if row["home_score"] is not None and row["ftr"] is not None
    }

    # Augment backtest rows with odds
    bt_feats = feats[feats["_is_backtest"]].copy()
    for col in ["odds_home", "odds_draw", "odds_away", "ftr",
                "home_fduk", "away_fduk", "match_date_d", "league_name"]:
        bt_feats[col] = bt_feats["match_id"].map(
            lambda mid, c=col: odds_map.get(mid, {}).get(c)
        )

    log.info(f"Backtest features ready: {len(bt_feats)} rows")
    return bt_feats


# ── Step 5: Simulate betting ──────────────────────────────────────────────────

def simulate_bets(bt_feats: pd.DataFrame, model: BettingModel) -> list:
    EXCLUDE = {"target", "match_id", "_is_backtest", "match_date",
               "odds_home", "odds_draw", "odds_away",
               "ftr", "home_fduk", "away_fduk", "match_date_d", "league_name"}

    # Get all predictions at once
    X = bt_feats[model.feature_cols].copy()
    probas = model.predict_proba(X)  # shape: (n, 3), columns: [away, draw, home]

    bankroll = STARTING_BANKROLL
    bets = []

    indices = bt_feats.index.tolist()

    for i, idx in enumerate(indices):
        row = bt_feats.loc[idx]
        proba = probas[i]  # [away_prob, draw_prob, home_prob]

        odds_h = row.get("odds_home")
        odds_d = row.get("odds_draw")
        odds_a = row.get("odds_away")
        ftr    = row.get("ftr")

        if not ftr or ftr not in RESULT_MAP:
            continue
        if any(v is None or (isinstance(v, float) and np.isnan(v))
               for v in [odds_h, odds_d, odds_a]):
            continue
        if not all(isinstance(v, (int, float)) and v > 0
                   for v in [odds_h, odds_d, odds_a]):
            continue

        actual_target = RESULT_MAP[ftr]

        # These are Pinnacle closing odds — already the sharpest reference.
        # Vig-remove to get true market probs (FDUK order: H/D/A)
        vig_raw = [implied_prob(odds_h), implied_prob(odds_d), implied_prob(odds_a)]
        vig_rem = remove_vig(vig_raw)
        # Reorder to match model: [away, draw, home]
        market_probs = [vig_rem[2], vig_rem[1], vig_rem[0]]

        outcome_map = {
            2: ("home", float(proba[2]), market_probs[2], float(odds_h)),
            1: ("draw", float(proba[1]), market_probs[1], float(odds_d)),
            0: ("away", float(proba[0]), market_probs[0], float(odds_a)),
        }

        for target_class, (label, model_p, market_p, best_odds) in outcome_map.items():
            if model_p < MIN_PROB:
                continue
            if not (MIN_ODDS <= best_odds <= MAX_ODDS):
                continue

            edge = model_p - market_p
            if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
                continue

            stake_pct = kelly_stake(model_p, best_odds)
            if stake_pct < MIN_STAKE_PCT:
                continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            won = (actual_target == target_class)
            pnl = stake_eur * (best_odds - 1) if won else -stake_eur
            bankroll = max(0.01, bankroll + pnl)

            bets.append({
                "date":        row.get("match_date_d"),
                "home":        row.get("home_fduk", ""),
                "away":        row.get("away_fduk", ""),
                "selection":   label,
                "model_prob":  round(model_p, 4),
                "market_prob": round(market_p, 4),
                "edge":        round(edge, 4),
                "odds":        round(best_odds, 3),
                "stake_pct":   round(stake_pct * 100, 2),
                "stake_eur":   stake_eur,
                "won":         won,
                "pnl":         round(pnl, 2),
                "confidence":  confidence_label(edge, stake_pct),
                "bankroll":    round(bankroll, 2),
            })

    return bets


# ── Step 6: Print report ──────────────────────────────────────────────────────

def print_report(bets: list):
    W = 65
    print("\n" + "=" * W)
    print("  WALK-FORWARD BACKTEST: Jan 1 – Apr 3, 2026")
    print("  Soccer | Pinnacle Closing Odds | 25% Fractional Kelly")
    print("=" * W)

    if not bets:
        print("  No value bets found in the period.")
        print("=" * W)
        return

    df = pd.DataFrame(bets)
    total    = len(df)
    won      = df["won"].sum()
    staked   = df["stake_eur"].sum()
    pnl      = df["pnl"].sum()
    final_bk = df["bankroll"].iloc[-1]
    roi      = pnl / staked * 100 if staked > 0 else 0
    yield_p  = (final_bk - STARTING_BANKROLL) / STARTING_BANKROLL * 100

    print(f"\n  Starting bankroll : €{STARTING_BANKROLL:.2f}")
    print(f"  Final bankroll    : €{final_bk:.2f}  ({yield_p:+.1f}%)")
    print(f"\n  Total bets        : {total}")
    print(f"  Won / Lost        : {won} / {total - won}  ({won/total*100:.1f}% win rate)")
    print(f"  Total staked      : €{staked:.2f}")
    print(f"  Net P&L           : €{pnl:+.2f}")
    print(f"  ROI vs staked     : {roi:+.2f}%")

    # By confidence
    print(f"\n  {'─'*W}")
    print("  By Confidence")
    for conf in ["HIGH", "MEDIUM", "LOW"]:
        sub = df[df["confidence"] == conf]
        if not len(sub): continue
        w   = sub["won"].sum()
        p   = sub["pnl"].sum()
        s   = sub["stake_eur"].sum()
        r   = p / s * 100 if s > 0 else 0
        print(f"    {conf:6s}  bets={len(sub):3d}  W={w}/{len(sub)}  "
              f"P&L={p:+.2f}€  ROI={r:+.1f}%")

    # By selection
    print(f"\n  {'─'*W}")
    print("  By Selection Type")
    for sel in ["home", "draw", "away"]:
        sub = df[df["selection"] == sel]
        if not len(sub): continue
        w = sub["won"].sum()
        p = sub["pnl"].sum()
        s = sub["stake_eur"].sum()
        r = p / s * 100 if s > 0 else 0
        print(f"    {sel:5s}  bets={len(sub):3d}  W={w}/{len(sub)}  "
              f"P&L={p:+.2f}€  ROI={r:+.1f}%")

    # Monthly
    print(f"\n  {'─'*W}")
    print("  Monthly Breakdown")
    df["month"] = df["date"].apply(lambda d: str(d)[:7] if d else "?")
    for month, sub in df.groupby("month"):
        w   = sub["won"].sum()
        p   = sub["pnl"].sum()
        bk  = sub["bankroll"].iloc[-1]
        print(f"    {month}  bets={len(sub):3d}  W={w}/{len(sub)}  "
              f"P&L={p:+.2f}€  Bankroll=€{bk:.2f}")

    # Weekly bankroll curve
    print(f"\n  {'─'*W}")
    print("  Weekly Bankroll Curve")
    prev = STARTING_BANKROLL
    df["week"] = df["date"].apply(
        lambda d: max(0, (datetime.combine(d, datetime.min.time()) -
                          datetime(2026, 1, 1)).days // 7) if d else 0
    )
    for week, sub in df.groupby("week"):
        bk    = sub["bankroll"].iloc[-1]
        delta = bk - prev
        bar_n = min(30, max(0, int(abs(delta) * 2)))
        bar   = ("▲" if delta >= 0 else "▼") * bar_n or "·"
        wk_d  = (datetime(2026, 1, 1) + timedelta(weeks=int(week))).date()
        print(f"    Wk {week+1:2d} ({wk_d})  €{bk:7.2f}  {delta:+.2f}€  {bar}")
        prev = bk

    # Drawdown
    peaks = np.maximum.accumulate([STARTING_BANKROLL] + df["bankroll"].tolist())
    bk_arr = np.array([STARTING_BANKROLL] + df["bankroll"].tolist())
    max_dd = float(np.max((peaks - bk_arr) / peaks * 100))

    print(f"\n  Max drawdown      : {max_dd:.1f}%")
    print(f"  Avg stake / bet   : €{df['stake_eur'].mean():.2f}")
    print(f"  Avg edge          : {df['edge'].mean()*100:.1f}%")
    print(f"  Avg odds          : {df['odds'].mean():.2f}")

    # Top wins/losses
    print(f"\n  {'─'*W}")
    print("  Top 5 Winners")
    for _, b in df[df["won"]].nlargest(5, "pnl").iterrows():
        print(f"    {b['date']}  {b['home']} v {b['away']}  "
              f"[{b['selection']}] @{b['odds']:.2f}  +€{b['pnl']:.2f}")

    print("\n  Top 5 Losers")
    for _, b in df[~df["won"]].nsmallest(5, "pnl").iterrows():
        print(f"    {b['date']}  {b['home']} v {b['away']}  "
              f"[{b['selection']}] @{b['odds']:.2f}  -€{abs(b['pnl']):.2f}")

    print("\n" + "=" * W)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_backtest():
    # Download FDUK 2025/26 season
    fduk_df = fetch_fduk_season("2526")
    if fduk_df.empty:
        log.error("No FDUK data — aborting")
        return

    # Filter to backtest window
    bt_mask  = (fduk_df["match_date"].dt.date >= BACKTEST_START) & \
               (fduk_df["match_date"].dt.date <= BACKTEST_END)
    fduk_bt  = fduk_df[bt_mask].copy()
    log.info(f"Backtest window: {len(fduk_bt)} matches ({BACKTEST_START} – {BACKTEST_END})")

    # Load full history from DB (includes some 2025/26 season matches)
    hist_df = load_soccer_history()

    # Remove any DB matches that overlap with backtest window to avoid double-counting
    hist_pre = hist_df[hist_df["match_date"].dt.date < BACKTEST_START].copy()
    log.info(f"Pre-2026 history: {len(hist_pre)} matches")

    # Build features in one pass
    bt_feats = build_all_features(hist_pre, fduk_bt)
    if bt_feats.empty:
        log.error("Feature building returned empty — aborting")
        return

    # Load model
    model = BettingModel.load("soccer")
    if model is None:
        log.error("Soccer model not found")
        return

    log.info(f"Model version: {model.version}, features: {len(model.feature_cols)}")

    # Check feature alignment
    missing = [c for c in model.feature_cols if c not in bt_feats.columns]
    if missing:
        log.warning(f"Missing features in backtest data: {missing}")

    # Simulate
    bets = simulate_bets(bt_feats, model)
    log.info(f"Simulation complete: {len(bets)} bets placed")

    print_report(bets)

    # Save CSV
    if bets:
        out = Path("/app/data/backtest_2026_q1.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(bets).to_csv(out, index=False)
        log.info(f"Saved to {out}")


if __name__ == "__main__":
    run_backtest()
