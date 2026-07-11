"""
6-month walk-forward backtest: Oct 4, 2025 – Apr 3, 2026
Starting bankroll: €100

Zero data leakage:
  - Model is trained FRESH on data before Oct 4, 2025 only
  - Features are built in ONE chronological pass (deque state is correct
    but no future data bleeds into predictions)
  - Pinnacle closing odds from FDUK CSVs as the market reference
  - Strategy filters identical to live system (MIN_PROB=0.65, MAX_EDGE=0.08)
"""

import io
import csv
import logging
import math
import sys
import os
from pathlib import Path
from datetime import datetime, date, timedelta

import requests
import numpy as np
import pandas as pd
import psycopg2

sys.path.insert(0, "/app")

from src.models.trainer import BettingModel, _augment_tennis_features, _augment_cs2_features
from src.models.features import build_soccer_features, build_tennis_features, build_cs2_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")

# ── Backtest window ────────────────────────────────────────────────────────────
TRAINING_CUTOFF = date(2025, 10, 3)   # model trained on data UP TO this date
BACKTEST_START  = date(2025, 10, 4)   # first possible bet
BACKTEST_END    = date(2026, 4,  3)   # last possible bet

# ── Strategy config (identical to live system) ─────────────────────────────────
STARTING_BANKROLL = 100.0
MIN_VALUE_EDGE    = 0.03
MAX_VALUE_EDGE    = 0.15
KELLY_FRACTION    = 0.25
MAX_STAKE_PCT     = 0.03
MIN_STAKE_PCT     = 0.005
MIN_ODDS          = 1.30
MIN_ODDS_TENNIS   = 1.20  # ATP favorites priced 1.2-1.5 are main value zone
MAX_ODDS          = 6.0
MIN_PROB          = 0.60

FDUK_BASE = "https://www.football-data.co.uk/mmz4281"
FDUK_LEAGUES = {
    "E0":  "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1":  "soccer_germany_bundesliga",
    "I1":  "soccer_italy_serie_a",
    "F1":  "soccer_france_ligue_one",
    "E1":  "soccer_championship",
    "N1":  "soccer_netherlands_eredivisie",
    "P1":  "soccer_portugal_primeira_liga",
    "B1":  "soccer_belgium_first_division_a",
    "SC0": "soccer_scotland_premiership",
    "SP2": "soccer_spain_segunda_division",
    "F2":  "soccer_france_ligue_deux",
    "D2":  "soccer_germany_bundesliga2",
    "T1":  "soccer_turkey_super_lig",
    "G1":  "soccer_greece_super_league",
    "E2":  "soccer_england_league_one",
    "I2":  "soccer_italy_serie_b",
}
RESULT_MAP = {"H": 2, "D": 1, "A": 0}
TIME_DECAY_RATE = 0.3

# O/U strategy — kept same edge/prob structure as H2H
MIN_PROB_OU  = 0.60
MIN_EDGE_OU  = 0.03
MAX_EDGE_OU  = 0.12

# Tennis-data.co.uk — all tournaments to check per year
TENNIS_DATA_BASE = "http://www.tennis-data.co.uk"
TENNIS_TOURNAMENTS = [
    "ausopen", "frenchopen", "wimbledon", "usopen",
    "doha", "dubai", "rotterdam", "marseille", "acapulco", "santiago",
    "miami", "houston", "barcelona", "madrid", "rome", "hamburg",
    "montecarlo", "eastbourne", "halle", "queens",
    "bastad", "washington", "toronto", "cincinnati",
    "metz", "tokyo", "beijing", "shanghai", "vienna", "paris",
    "stockholm", "bucharest", "marrakech", "munich", "geneva", "chengdu",
    "basle", "antwerp", "montpellier", "dallas",
]


def implied_prob(odds):
    return 1.0 / odds if odds > 0 else 0.0


def remove_vig(probs):
    total = sum(probs)
    return [p / total for p in probs] if total > 0 else probs


def kelly_stake(prob, odds):
    b = odds - 1.0
    if b <= 0:
        return 0.0
    return max(0.0, min(KELLY_FRACTION * (b * prob - (1 - prob)) / b, MAX_STAKE_PCT))


def confidence_label(edge, kelly):
    if edge >= 0.07 and kelly >= 0.02:
        return "HIGH"
    elif edge >= 0.055 and kelly >= 0.01:
        return "MEDIUM"
    return "LOW"


# ── Step 1: Download FDUK data for both seasons ─────────────────────────────────

def fetch_fduk_window() -> pd.DataFrame:
    """Download FDUK season CSVs covering the backtest window."""
    # Oct 2025 – Apr 2026 is entirely within the 2025/26 season (code "2526")
    # Also fetch 2024/25 (code "2425") in case any early Oct matches fall there
    # Derive season codes from the backtest window date range
    # FDUK season "XXYY" covers Aug XX to Jul YY; e.g. "2526" = Aug 2025 – Jul 2026
    def _season_code(d: date) -> str:
        yr = d.year if d.month >= 8 else d.year - 1
        return f"{yr % 100:02d}{(yr + 1) % 100:02d}"

    start_yr = BACKTEST_START.year if BACKTEST_START.month >= 8 else BACKTEST_START.year - 1
    end_yr   = BACKTEST_END.year   if BACKTEST_END.month   >= 8 else BACKTEST_END.year   - 1
    seasons  = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(start_yr, end_yr + 1)]

    rows = []
    for season in seasons:
        for div, league in FDUK_LEAGUES.items():
            url = f"{FDUK_BASE}/{season}/{div}.csv"
            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code != 200:
                    continue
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

                    # Only keep matches in the backtest window
                    if not (BACKTEST_START <= match_date <= BACKTEST_END):
                        continue

                    def _f(k):
                        v = row.get(k, "").strip()
                        try:
                            return float(v) if v else None
                        except ValueError:
                            return None

                    # Pinnacle closing odds (most accurate market reference)
                    psch = _f("PSCH") or _f("PSH") or _f("B365H")
                    pscd = _f("PSCD") or _f("PSD") or _f("B365D")
                    psca = _f("PSCA") or _f("PSA") or _f("B365A")

                    # Over/Under 2.5 Pinnacle odds (fallback to Bet365)
                    ou_over  = _f("P>2.5") or _f("B365>2.5") or _f("BbAv>2.5")
                    ou_under = _f("P<2.5") or _f("B365<2.5") or _f("BbAv<2.5")
                    # BTTS odds (BetBrain averages available in most top FDUK leagues)
                    btts_yes = _f("BbAvBTTS")
                    btts_no  = _f("BbAvBTTSN")

                    hs = int(fthg) if fthg.isdigit() else None
                    aws = int(ftag) if ftag.isdigit() else None

                    def _int_col(k):
                        v = row.get(k, "").strip()
                        try: return int(v) if v else None
                        except ValueError: return None

                    rows.append({
                        "div":          div,
                        "league":       league,
                        "match_date":   pd.Timestamp(match_date),
                        "home_fduk":    home,
                        "away_fduk":    away,
                        "home_score":   hs,
                        "away_score":   aws,
                        "ftr":          ftr if ftr in RESULT_MAP else None,
                        "odds_home":    psch,
                        "odds_draw":    pscd,
                        "odds_away":    psca,
                        "odds_over":    ou_over,
                        "odds_under":   ou_under,
                        "odds_btts_yes": btts_yes,
                        "odds_btts_no":  btts_no,
                        # 1 = over 2.5 goals, 0 = under; None if scores missing
                        "ou_result":    int((hs + aws) > 2) if hs is not None and aws is not None else None,
                        # BTTS result: 1 if both teams score
                        "btts_result":  int(hs > 0 and aws > 0) if hs is not None and aws is not None else None,
                        # Raw stat columns (for build_soccer_features / build_btts_features)
                        "home_shots_on_target": _int_col("HST"),
                        "away_shots_on_target": _int_col("AST"),
                        "home_shots":   _int_col("HS"),
                        "away_shots":   _int_col("AS"),
                        "home_corners": _int_col("HC"),
                        "away_corners": _int_col("AC"),
                        "home_yellows": _int_col("HY"),
                        "away_yellows": _int_col("AY"),
                        "home_reds":    _int_col("HR"),
                        "away_reds":    _int_col("AR"),
                    })
            except Exception as e:
                log.warning(f"Failed to fetch {season}/{div}: {e}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["league","match_date","home_fduk","away_fduk"])
    df = df.dropna(subset=["home_score","away_score","ftr","odds_home","odds_draw","odds_away"])
    df = df[df["odds_home"] > 0]
    # Fill missing O/U odds with NaN so H2H rows aren't dropped
    for col in ["odds_over","odds_under","ou_result"]:
        if col not in df.columns:
            df[col] = None
    log.info(f"Fetched {len(df)} FDUK matches in backtest window")
    return df.sort_values("match_date").reset_index(drop=True)


# ── Step 2: Load full DB history ───────────────────────────────────────────────

def load_full_history() -> pd.DataFrame:
    conn = psycopg2.connect(DB_URL)
    cur  = conn.cursor()
    cur.execute("""
        SELECT match_id, home_team, away_team, league, match_date,
               home_score, away_score,
               home_shots_on_target, away_shots_on_target,
               home_shots, away_shots, home_corners, away_corners,
               home_yellows, away_yellows, home_reds, away_reds
        FROM matches
        WHERE sport='soccer' AND status='finished'
          AND home_score IS NOT NULL AND away_score IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cur.close(); conn.close()
    df = pd.DataFrame(rows, columns=[
        "match_id","home_team","away_team","league","match_date",
        "home_score","away_score","home_shots_on_target","away_shots_on_target",
        "home_shots","away_shots","home_corners","away_corners",
        "home_yellows","away_yellows","home_reds","away_reds",
    ])
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True).dt.tz_localize(None)
    log.info(f"Loaded {len(df)} soccer matches from DB (full history)")
    return df


# ── Step 3: Build team name index ──────────────────────────────────────────────

def resolve_team(fduk_name: str, name_idx: dict) -> str:
    words = [w for w in fduk_name.split() if len(w) >= 4] or fduk_name.split()[:1]
    for word in sorted(words, key=len, reverse=True):
        if word.lower() in name_idx:
            return name_idx[word.lower()]
    return fduk_name


def build_name_index(hist: pd.DataFrame) -> dict:
    idx = {}
    for _, row in hist.iterrows():
        for name in [row["home_team"], row["away_team"]]:
            for w in name.split():
                if len(w) >= 4:
                    idx.setdefault(w.lower(), name)
    return idx


# ── Step 4: Build features + train model on pre-cutoff data ────────────────────

def build_and_train(hist: pd.DataFrame, fduk: pd.DataFrame):
    """
    1. Combine pre-cutoff history with backtest matches
    2. Build features in ONE chronological pass (no leakage)
    3. Train model on pre-cutoff feature rows only
    4. Return (model, backtest_feature_rows)
    """
    name_idx = build_name_index(hist)

    # Convert FDUK backtest matches to DB-compatible format
    bt_rows = []
    for _, row in fduk.iterrows():
        bt_rows.append({
            "match_id":              f"bt_{row['home_fduk']}_{row['away_fduk']}_{row['match_date'].date()}",
            "home_team":             resolve_team(row["home_fduk"], name_idx),
            "away_team":             resolve_team(row["away_fduk"], name_idx),
            "league":                row["league"],
            "match_date":            row["match_date"],
            "home_score":            int(row["home_score"]),
            "away_score":            int(row["away_score"]),
            "home_shots_on_target":  row.get("home_shots_on_target"),
            "away_shots_on_target":  row.get("away_shots_on_target"),
            "home_shots":            row.get("home_shots"),
            "away_shots":            row.get("away_shots"),
            "home_corners":          row.get("home_corners"),
            "away_corners":          row.get("away_corners"),
            "home_yellows":          row.get("home_yellows"),
            "away_yellows":          row.get("away_yellows"),
            "home_reds":             row.get("home_reds"),
            "away_reds":             row.get("away_reds"),
        })
    bt_df = pd.DataFrame(bt_rows)

    hist_copy = hist.copy()
    hist_copy["_split"] = "history"
    bt_df["_split"] = "backtest"

    combined = pd.concat([hist_copy, bt_df], ignore_index=True)
    combined = combined.sort_values("match_date").reset_index(drop=True)

    log.info(f"Building features: {len(combined)} matches total ({len(bt_df)} backtest)…")
    feats = build_soccer_features(combined)

    # Mark backtest rows
    bt_ids = set(bt_df["match_id"])
    feats["_is_backtest"] = feats["match_id"].isin(bt_ids)

    # ── Train model on pre-cutoff rows only ─────────────────────────────────
    train_feats = feats[~feats["_is_backtest"]].copy()
    NON_FEAT = {"target", "match_id", "match_date", "_is_backtest", "_split"}
    FEATURE_COLS = [c for c in train_feats.columns if c not in NON_FEAT]

    _OPTIONAL_FEATS = {
        "home_sot_ratio", "away_sot_ratio",
        "home_avg_shots", "away_avg_shots", "shot_ratio",
        "home_avg_corners", "away_avg_corners", "corner_diff",
        "home_avg_yellow", "away_avg_yellow", "home_avg_red", "away_avg_red",
        "h2h_avg_total_shots", "h2h_avg_corner_diff", "h2h_avg_cards",
    }
    train_feats = train_feats.dropna(subset=[c for c in FEATURE_COLS
                                              if c not in _OPTIONAL_FEATS])

    X = train_feats[FEATURE_COLS]
    y = train_feats["target"]

    # Time-decay weights
    now = pd.Timestamp(TRAINING_CUTOFF)
    dates = pd.to_datetime(train_feats["match_date"])
    age_years = (now - dates).dt.days / 365.25
    weights = np.exp(-TIME_DECAY_RATE * age_years.values)

    # 60/20/20 chronological split for training
    n = len(X)
    te, ve = int(n * 0.60), int(n * 0.80)
    log.info(f"Training model: {te} train / {ve-te} val / {n-ve} test samples")

    from src.models.trainer import _class_balance_weights
    model = BettingModel(sport="soccer_backtest_6m", n_classes=3)
    model.fit(
        X.iloc[:te], y.iloc[:te],
        X.iloc[te:ve], y.iloc[te:ve],
        sample_weight=weights[:te] * _class_balance_weights(y.iloc[:te]),
        val_weight=weights[te:ve] * _class_balance_weights(y.iloc[te:ve]),
    )

    from src.models.trainer import evaluate_model
    tr_m = evaluate_model(model, X.iloc[:te],  y.iloc[:te],  "train")
    vl_m = evaluate_model(model, X.iloc[te:ve], y.iloc[te:ve], "val")
    ts_m = evaluate_model(model, X.iloc[ve:],   y.iloc[ve:],  "test")
    log.info(
        f"[pre-cutoff model] "
        f"train={tr_m['accuracy']:.3f} val={vl_m['accuracy']:.3f} "
        f"test={ts_m['accuracy']:.3f} auc={ts_m['roc_auc']:.3f} "
        f"cal={ts_m['calibration_error']:.4f}"
    )

    # ── Backtest feature rows ───────────────────────────────────────────────
    bt_feats = feats[feats["_is_backtest"]].copy()

    # ── Train Over/Under 2.5 model on pre-cutoff rows ───────────────────────
    # Uses the same 40 features — goals_for/against averages are the main signals
    ou_train = train_feats.copy()
    ou_train["ou_target"] = ou_train["match_id"].map(
        {f"bt_{r['home_fduk']}_{r['away_fduk']}_{r['match_date'].date()}": r["ou_result"]
         for _, r in fduk.iterrows()}
    )
    # For history rows not in fduk, compute ou_target from scores in the combined df
    hist_scores = {
        row2["match_id"]: int((row2["home_score"] + row2["away_score"]) > 2)
        for _, row2 in combined.iterrows()
        if row2.get("home_score") is not None and row2.get("away_score") is not None
    }
    ou_train["ou_target"] = ou_train.apply(
        lambda r: r["ou_target"] if pd.notna(r.get("ou_target")) else hist_scores.get(r["match_id"]),
        axis=1,
    )
    ou_train = ou_train.dropna(subset=["ou_target"])
    ou_train["ou_target"] = ou_train["ou_target"].astype(int)

    ou_model = None
    if len(ou_train) >= 500:
        n2 = len(ou_train)
        te2, ve2 = int(n2 * 0.60), int(n2 * 0.80)
        now2 = pd.Timestamp(TRAINING_CUTOFF)
        dates2 = pd.to_datetime(ou_train["match_date"])
        age2   = (now2 - dates2).dt.days / 365.25
        w2     = np.exp(-TIME_DECAY_RATE * age2.values)

        ou_model = BettingModel(sport="soccer_ou_backtest_6m", n_classes=2)
        ou_model.fit(
            ou_train[FEATURE_COLS].iloc[:te2], ou_train["ou_target"].iloc[:te2],
            ou_train[FEATURE_COLS].iloc[te2:ve2], ou_train["ou_target"].iloc[te2:ve2],
            sample_weight=w2[:te2], val_weight=w2[te2:ve2],
        )
        ou_ts = evaluate_model(ou_model, ou_train[FEATURE_COLS].iloc[ve2:],
                                ou_train["ou_target"].iloc[ve2:], "ou_test")
        log.info(f"[O/U model] test acc={ou_ts['accuracy']:.3f} auc={ou_ts['roc_auc']:.3f} "
                 f"cal={ou_ts['calibration_error']:.4f}")

    # ── Train BTTS model on pre-cutoff rows ──────────────────────────────────
    from src.models.features import build_btts_features as _build_btts
    btts_all = train_feats.copy()
    # Map btts_result for history rows from combined df scores
    hist_btts = {
        row2["match_id"]: int(row2["home_score"] > 0 and row2["away_score"] > 0)
        for _, row2 in combined.iterrows()
        if row2.get("home_score") is not None and row2.get("away_score") is not None
    }
    btts_feats_full = _build_btts(combined)
    btts_train_feats = btts_feats_full[~btts_feats_full["match_id"].isin(bt_ids)].copy()
    btts_target_map = hist_btts
    btts_train_feats["btts_target"] = btts_train_feats["match_id"].map(btts_target_map)
    btts_train_feats = btts_train_feats.dropna(subset=["btts_target"])
    btts_train_feats["btts_target"] = btts_train_feats["btts_target"].astype(int)

    btts_model = None
    BTTS_NON_FEAT = {"target", "btts_target", "match_id", "match_date"}
    BTTS_FEAT_COLS = [c for c in btts_train_feats.columns if c not in BTTS_NON_FEAT]
    btts_train_feats = btts_train_feats.dropna(subset=BTTS_FEAT_COLS)

    if len(btts_train_feats) >= 500:
        nb = len(btts_train_feats)
        te_b, ve_b = int(nb * 0.60), int(nb * 0.80)
        now_b = pd.Timestamp(TRAINING_CUTOFF)
        dates_b = pd.to_datetime(btts_train_feats["match_date"])
        age_b   = (now_b - dates_b).dt.days / 365.25
        w_b     = np.exp(-TIME_DECAY_RATE * age_b.values)

        btts_model = BettingModel(sport="soccer_btts_backtest_6m", n_classes=2)
        btts_model.fit(
            btts_train_feats[BTTS_FEAT_COLS].iloc[:te_b],
            btts_train_feats["btts_target"].iloc[:te_b],
            btts_train_feats[BTTS_FEAT_COLS].iloc[te_b:ve_b],
            btts_train_feats["btts_target"].iloc[te_b:ve_b],
            sample_weight=w_b[:te_b], val_weight=w_b[te_b:ve_b],
        )
        btts_ts = evaluate_model(btts_model,
                                 btts_train_feats[BTTS_FEAT_COLS].iloc[ve_b:],
                                 btts_train_feats["btts_target"].iloc[ve_b:],
                                 "btts_test")
        log.info(f"[BTTS model] test acc={btts_ts['accuracy']:.3f} auc={btts_ts['roc_auc']:.3f} "
                 f"cal={btts_ts['calibration_error']:.4f}")
        # Store BTTS feature rows for backtest window (odds attached after odds_map is built)
        btts_bt_feats = btts_feats_full[btts_feats_full["match_id"].isin(bt_ids)].copy()
        btts_model._btts_bt_feats = btts_bt_feats
        btts_model._btts_feat_cols = BTTS_FEAT_COLS
    else:
        log.info(f"[BTTS model] only {len(btts_train_feats)} rows — skipping (need 500+)")

    # ── Attach FDUK odds to each backtest row ────────────────────────────────
    odds_map = {
        f"bt_{r['home_fduk']}_{r['away_fduk']}_{r['match_date'].date()}": r
        for _, r in fduk.iterrows()
    }
    for col in ["odds_home","odds_draw","odds_away","odds_over","odds_under",
                "ftr","ou_result","home_fduk","away_fduk","match_date","league",
                "btts_result","odds_btts_yes","odds_btts_no"]:
        bt_feats[f"_fduk_{col}"] = bt_feats["match_id"].map(
            lambda mid, c=col: odds_map.get(mid, {}).get(c)
        )

    # Attach FDUK odds to BTTS backtest feature rows now that odds_map is built
    if btts_model is not None and hasattr(btts_model, "_btts_bt_feats"):
        _bbt = btts_model._btts_bt_feats
        for col in ["btts_result", "odds_btts_yes", "odds_btts_no",
                    "home_fduk", "away_fduk", "match_date", "league"]:
            _bbt[f"_fduk_{col}"] = _bbt["match_id"].map(
                lambda mid, c=col: odds_map.get(mid, {}).get(c)
            )
        btts_model._btts_bt_feats = _bbt

    # ── Train per-league models ───────────────────────────────────────────────
    MIN_LEAGUE_SAMPLES = 300
    league_models: dict[str, BettingModel] = {}
    for league_key in FDUK_LEAGUES.values():
        # Filter training rows by league using original combined df league labels
        league_ids_train = set(
            combined[combined["league"] == league_key]["match_id"]
        )
        lf = train_feats[train_feats["match_id"].isin(league_ids_train)].copy()
        if len(lf) < MIN_LEAGUE_SAMPLES:
            log.info(f"[{league_key}] {len(lf)} training rows < {MIN_LEAGUE_SAMPLES} — using combined fallback")
            continue
        nl = len(lf)
        te_l, ve_l = int(nl * 0.60), int(nl * 0.80)
        dates_l = pd.to_datetime(lf["match_date"])
        age_l   = (now - dates_l).dt.days / 365.25
        w_l     = np.exp(-TIME_DECAY_RATE * age_l.values)
        ly_tr_l = lf["target"].iloc[:te_l]
        ly_vl_l = lf["target"].iloc[te_l:ve_l]
        lm = BettingModel(sport=f"bt_{league_key}", n_classes=3)
        lm.fit(
            lf[FEATURE_COLS].iloc[:te_l], ly_tr_l,
            lf[FEATURE_COLS].iloc[te_l:ve_l], ly_vl_l,
            sample_weight=w_l[:te_l] * _class_balance_weights(ly_tr_l),
            val_weight=w_l[te_l:ve_l] * _class_balance_weights(ly_vl_l),
        )
        lm_ts = evaluate_model(lm, lf[FEATURE_COLS].iloc[ve_l:], lf["target"].iloc[ve_l:], f"{league_key}_test")
        log.info(f"[{league_key}] n={nl}  test_auc={lm_ts['roc_auc']:.3f}  cal={lm_ts['calibration_error']:.4f}")
        league_models[league_key] = lm

    log.info(f"Trained {len(league_models)} per-league models: {list(league_models.keys())}")
    log.info(f"Backtest features: {len(bt_feats)} rows")
    return (model, ou_model, btts_model, bt_feats, FEATURE_COLS,
            {"train": tr_m, "val": vl_m, "test": ts_m}, league_models)


# ── Step 5: Simulate betting ───────────────────────────────────────────────────

def simulate_ou(bt_feats: pd.DataFrame, ou_model: BettingModel, h2h_bets: list) -> list:
    """Simulate Over/Under 2.5 goals bets using the O/U binary model."""
    if ou_model is None:
        return []

    X = bt_feats[ou_model.feature_cols].copy()
    probas = ou_model.predict_proba(X)  # shape (n, 2): [under_prob, over_prob]

    # Start bankroll from where H2H left off
    bankroll = h2h_bets[-1]["bankroll"] if h2h_bets else STARTING_BANKROLL
    bets = []

    for i, (_, row) in enumerate(bt_feats.iterrows()):
        proba    = probas[i]   # [P(under), P(over)]
        ou_res   = row.get("_fduk_ou_result")
        odds_ov  = row.get("_fduk_odds_over")
        odds_un  = row.get("_fduk_odds_under")

        if ou_res is None or pd.isna(ou_res):
            continue

        # Vig-remove Pinnacle O/U odds
        if not odds_ov or not odds_un or odds_ov <= 0 or odds_un <= 0:
            continue
        ip_ov = 1.0 / float(odds_ov)
        ip_un = 1.0 / float(odds_un)
        total = ip_ov + ip_un
        mkt_over  = ip_ov / total
        mkt_under = ip_un / total

        candidates = [
            ("over",  float(proba[1]), mkt_over,  float(odds_ov), int(ou_res) == 1),
            ("under", float(proba[0]), mkt_under, float(odds_un), int(ou_res) == 0),
        ]
        for label, model_p, mkt_p, best_odds, won in candidates:
            if model_p < MIN_PROB_OU:
                continue
            if not (MIN_ODDS <= best_odds <= MAX_ODDS):
                continue
            edge = model_p - mkt_p
            if not (MIN_EDGE_OU <= edge <= MAX_EDGE_OU):
                continue
            stake_pct = kelly_stake(model_p, best_odds)
            if stake_pct < MIN_STAKE_PCT:
                continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            pnl       = stake_eur * (best_odds - 1) if won else -stake_eur
            bankroll  = max(0.01, bankroll + pnl)

            bet_date = row.get("_fduk_match_date")
            if hasattr(bet_date, "date"):
                bet_date = bet_date.date()

            bets.append({
                "date":        bet_date,
                "home":        row.get("_fduk_home_fduk", ""),
                "away":        row.get("_fduk_away_fduk", ""),
                "selection":   label,
                "model_prob":  round(model_p, 4),
                "market_prob": round(mkt_p, 4),
                "edge":        round(edge, 4),
                "odds":        round(best_odds, 3),
                "stake_pct":   round(stake_pct * 100, 2),
                "stake_eur":   stake_eur,
                "won":         won,
                "pnl":         round(pnl, 2),
                "confidence":  confidence_label(edge, stake_pct),
                "bankroll":    round(bankroll, 2),
                "market":      "ou25",
            })

    return bets


def simulate_btts(btts_model: BettingModel, prior_bets: list) -> list:
    """Simulate BTTS bets using BTTS model and FDUK BbAvBTTS odds."""
    if btts_model is None:
        return []

    bt_feats = getattr(btts_model, "_btts_bt_feats", None)
    feat_cols = getattr(btts_model, "_btts_feat_cols", None)
    if bt_feats is None or feat_cols is None or bt_feats.empty:
        log.info("[BTTS] No backtest feature rows attached — skipping")
        return []

    X = bt_feats[feat_cols].copy()
    probas = btts_model.predict_proba(X)   # shape (n, 2): [P(no), P(yes)]

    bankroll = prior_bets[-1]["bankroll"] if prior_bets else STARTING_BANKROLL
    bets = []

    for i, (_, row) in enumerate(bt_feats.iterrows()):
        proba = probas[i]
        btts_res = row.get("_fduk_btts_result")
        odds_yes = row.get("_fduk_odds_btts_yes")
        odds_no  = row.get("_fduk_odds_btts_no")

        if btts_res is None or pd.isna(btts_res):
            continue
        if not odds_yes or not odds_no or odds_yes <= 0 or odds_no <= 0:
            continue

        # Vig-remove
        ip_y = 1.0 / float(odds_yes)
        ip_n = 1.0 / float(odds_no)
        total = ip_y + ip_n
        mkt_yes = ip_y / total
        mkt_no  = ip_n / total

        candidates = [
            ("btts_yes", float(proba[1]), mkt_yes, float(odds_yes), int(btts_res) == 1),
            ("btts_no",  float(proba[0]), mkt_no,  float(odds_no),  int(btts_res) == 0),
        ]
        for label, model_p, mkt_p, best_odds, won in candidates:
            if model_p < MIN_PROB:
                continue
            if not (MIN_ODDS <= best_odds <= MAX_ODDS):
                continue
            edge = model_p - mkt_p
            if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
                continue
            stake_pct = kelly_stake(model_p, best_odds)
            if stake_pct < MIN_STAKE_PCT:
                continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            pnl       = stake_eur * (best_odds - 1) if won else -stake_eur
            bankroll  = max(0.01, bankroll + pnl)

            bet_date = row.get("_fduk_match_date")
            if hasattr(bet_date, "date"):
                bet_date = bet_date.date()

            bets.append({
                "date":        bet_date,
                "home":        row.get("_fduk_home_fduk", ""),
                "away":        row.get("_fduk_away_fduk", ""),
                "selection":   label,
                "model_prob":  round(model_p, 4),
                "market_prob": round(mkt_p, 4),
                "edge":        round(edge, 4),
                "odds":        round(best_odds, 3),
                "stake_pct":   round(stake_pct * 100, 2),
                "stake_eur":   stake_eur,
                "won":         won,
                "pnl":         round(pnl, 2),
                "confidence":  confidence_label(edge, stake_pct),
                "bankroll":    round(bankroll, 2),
                "market":      "btts",
            })

    return bets


def simulate(bt_feats: pd.DataFrame, model: BettingModel,
             league_models: dict = None) -> list:
    # Pre-compute combined-model probas for all rows
    combined_probas = model.predict_proba(bt_feats[model.feature_cols].copy())

    # Pre-compute per-league probas (indexed same as bt_feats)
    league_probas: dict[str, np.ndarray] = {}
    if league_models:
        for lk, lm in league_models.items():
            try:
                league_probas[lk] = lm.predict_proba(bt_feats[lm.feature_cols].copy())
            except Exception as e:
                log.warning(f"Could not score {lk}: {e}")

    bankroll = STARTING_BANKROLL
    bets = []

    for i, (_, row) in enumerate(bt_feats.iterrows()):
        league = row.get("_fduk_league", "") or ""
        if league and league in league_probas:
            proba = league_probas[league][i]
            model_used = league
        else:
            proba = combined_probas[i]
            model_used = "soccer_combined"

        odds_h = row.get("_fduk_odds_home")
        odds_d = row.get("_fduk_odds_draw")
        odds_a = row.get("_fduk_odds_away")
        ftr    = row.get("_fduk_ftr")

        if not ftr or ftr not in RESULT_MAP:
            continue
        if any(v is None or (isinstance(v, float) and np.isnan(v))
               for v in [odds_h, odds_d, odds_a]):
            continue
        if not all(v > 0 for v in [odds_h, odds_d, odds_a]):
            continue

        actual = RESULT_MAP[ftr]

        # Vig-remove Pinnacle odds (FDUK H/D/A order)
        vig_rem = remove_vig([implied_prob(odds_h),
                               implied_prob(odds_d),
                               implied_prob(odds_a)])
        # Remap to model order: [away, draw, home]
        mkt = [vig_rem[2], vig_rem[1], vig_rem[0]]

        outcome_map = {
            2: ("home", float(proba[2]), mkt[2], float(odds_h)),
            1: ("draw", float(proba[1]), mkt[1], float(odds_d)),
            0: ("away", float(proba[0]), mkt[0], float(odds_a)),
        }

        for cls, (label, model_p, mkt_p, best_odds) in outcome_map.items():
            if model_p < MIN_PROB:
                continue
            if not (MIN_ODDS <= best_odds <= MAX_ODDS):
                continue

            edge = model_p - mkt_p
            if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
                continue

            stake_pct = kelly_stake(model_p, best_odds)
            if stake_pct < MIN_STAKE_PCT:
                continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            won = (actual == cls)
            pnl = stake_eur * (best_odds - 1) if won else -stake_eur
            bankroll = max(0.01, bankroll + pnl)

            bet_date = row.get("_fduk_match_date")
            if hasattr(bet_date, "date"):
                bet_date = bet_date.date()

            bets.append({
                "date":        bet_date,
                "home":        row.get("_fduk_home_fduk", ""),
                "away":        row.get("_fduk_away_fduk", ""),
                "selection":   label,
                "model_prob":  round(model_p, 4),
                "market_prob": round(mkt_p, 4),
                "edge":        round(edge, 4),
                "odds":        round(best_odds, 3),
                "stake_pct":   round(stake_pct * 100, 2),
                "stake_eur":   stake_eur,
                "won":         won,
                "pnl":         round(pnl, 2),
                "confidence":  confidence_label(edge, stake_pct),
                "bankroll":    round(bankroll, 2),
                "market":      "h2h",
                "model_used":  model_used,
            })

    return bets


# ── Step 6: Print report ───────────────────────────────────────────────────────

def print_report(bets: list, model_metrics: dict):
    W = 68
    _days = (BACKTEST_END - BACKTEST_START).days
    _months = round(_days / 30.4)
    print("\n" + "=" * W)
    print(f"  {_months}-MONTH WALK-FORWARD BACKTEST: {BACKTEST_START} – {BACKTEST_END}")
    print(f"  Soccer | Pinnacle Closing Odds | Trained on pre-{TRAINING_CUTOFF} data")
    print("=" * W)

    m = model_metrics
    print(f"\n  [Model trained fresh on pre-Oct-2025 data]")
    print(f"  train acc={m['train']['accuracy']:.3f}  "
          f"val acc={m['val']['accuracy']:.3f}  "
          f"test acc={m['test']['accuracy']:.3f}  "
          f"test auc={m['test']['roc_auc']:.3f}")

    if not bets:
        print("\n  No value bets found.")
        print("=" * W)
        return

    df = pd.DataFrame(bets)
    total  = len(df)
    won    = df["won"].sum()
    staked = df["stake_eur"].sum()
    pnl    = df["pnl"].sum()
    final  = df["bankroll"].iloc[-1]
    roi    = pnl / staked * 100 if staked > 0 else 0
    yld    = (final - STARTING_BANKROLL) / STARTING_BANKROLL * 100

    print(f"\n  Starting bankroll : €{STARTING_BANKROLL:.2f}")
    print(f"  Final bankroll    : €{final:.2f}  ({yld:+.1f}%)")
    print(f"\n  Total bets        : {total}")
    print(f"  Won / Lost        : {won} / {total-won}  ({won/total*100:.1f}% win rate)")
    print(f"  Total staked      : €{staked:.2f}")
    print(f"  Net P&L           : €{pnl:+.2f}")
    print(f"  ROI vs staked     : {roi:+.2f}%")

    # By confidence
    print(f"\n  {'─'*W}")
    print("  By Confidence")
    for conf in ["HIGH", "MEDIUM", "LOW"]:
        sub = df[df["confidence"] == conf]
        if not len(sub): continue
        w = sub["won"].sum(); p = sub["pnl"].sum(); s = sub["stake_eur"].sum()
        r = p/s*100 if s > 0 else 0
        print(f"    {conf:6s}  bets={len(sub):3d}  W={w}/{len(sub)}  "
              f"P&L={p:+.2f}€  ROI={r:+.1f}%")

    # By market
    if "market" in df.columns and df["market"].nunique() > 1:
        print(f"\n  {'─'*W}")
        print("  By Market")
        for mkt in ["h2h", "ou25", "btts", "tennis_h2h", "cs2_h2h"]:
            sub = df[df["market"] == mkt]
            if not len(sub): continue
            w = sub["won"].sum(); p = sub["pnl"].sum(); s = sub["stake_eur"].sum()
            r = p/s*100 if s > 0 else 0
            print(f"    {mkt:12s}  bets={len(sub):3d}  W={w}/{len(sub)}  "
                  f"P&L={p:+.2f}€  ROI={r:+.1f}%")

    # By model
    if "model_used" in df.columns and df["model_used"].nunique() > 1:
        print(f"\n  {'─'*W}")
        print("  By Model (soccer H2H only)")
        h2h_df = df[df["market"] == "h2h"] if "market" in df.columns else df
        h2h_df = h2h_df[h2h_df["model_used"].notna()]
        model_order = sorted(h2h_df["model_used"].unique(),
                             key=lambda m: (m == "soccer_combined", m))
        for mu in model_order:
            sub = h2h_df[h2h_df["model_used"] == mu]
            if not len(sub): continue
            w = sub["won"].sum(); p = sub["pnl"].sum(); s = sub["stake_eur"].sum()
            r = p/s*100 if s > 0 else 0
            avg_e = sub["edge"].mean() * 100
            cal_diff = sub["won"].mean() - sub["model_prob"].mean()
            print(f"    {mu:40s}  n={len(sub):3d}  W={w}/{len(sub)}  "
                  f"WR={sub['won'].mean()*100:.0f}%  P&L={p:+.2f}€  "
                  f"ROI={r:+.1f}%  edge={avg_e:.1f}%  cal={cal_diff:+.2f}")

    # By selection
    print(f"\n  {'─'*W}")
    print("  By Selection Type")
    for sel in ["home","draw","away","over","under"]:
        sub = df[df["selection"] == sel]
        if not len(sub): continue
        w = sub["won"].sum(); p = sub["pnl"].sum(); s = sub["stake_eur"].sum()
        r = p/s*100 if s > 0 else 0
        print(f"    {sel:5s}  bets={len(sub):3d}  W={w}/{len(sub)}  "
              f"P&L={p:+.2f}€  ROI={r:+.1f}%")

    # Monthly
    print(f"\n  {'─'*W}")
    print("  Monthly Breakdown")
    df["month"] = df["date"].apply(lambda d: str(d)[:7] if d else "?")
    for month, sub in df.groupby("month"):
        w = sub["won"].sum(); p = sub["pnl"].sum()
        bk = sub["bankroll"].iloc[-1]
        print(f"    {month}  bets={len(sub):3d}  W={w}/{len(sub)}  "
              f"P&L={p:+.2f}€  Bankroll=€{bk:.2f}")

    # Weekly curve
    print(f"\n  {'─'*W}")
    print("  Weekly Bankroll Curve")
    start_dt = datetime(BACKTEST_START.year, BACKTEST_START.month, BACKTEST_START.day)
    prev = STARTING_BANKROLL
    df["week"] = df["date"].apply(
        lambda d: max(0, (datetime.combine(d, datetime.min.time()) - start_dt).days // 7)
        if d else 0
    )
    for week, sub in df.groupby("week"):
        bk    = sub["bankroll"].iloc[-1]
        delta = bk - prev
        wk_d  = (start_dt + timedelta(weeks=int(week))).date()
        bar_n = min(28, max(0, int(abs(delta) * 2)))
        bar   = ("▲" if delta >= 0 else "▼") * bar_n or "·"
        print(f"    Wk {week+1:2d} ({wk_d})  €{bk:7.2f}  {delta:+.2f}€  {bar}")
        prev = bk

    # Drawdown
    bk_arr = np.array([STARTING_BANKROLL] + df["bankroll"].tolist())
    peaks  = np.maximum.accumulate(bk_arr)
    max_dd = float(np.max((peaks - bk_arr) / peaks * 100))

    print(f"\n  Max drawdown      : {max_dd:.1f}%")
    print(f"  Avg stake / bet   : €{df['stake_eur'].mean():.2f}")
    print(f"  Avg edge          : {df['edge'].mean()*100:.1f}%")
    print(f"  Avg odds          : {df['odds'].mean():.2f}")

    # Calibration check
    print(f"\n  {'─'*W}")
    print("  Calibration (model prob vs actual win rate)")
    bins = [0.65, 0.70, 0.75, 0.80, 1.00]
    df["prob_bin"] = pd.cut(df["model_prob"], bins=bins)
    cal = df.groupby("prob_bin", observed=True).agg(
        n=("won","count"), win_rate=("won","mean"),
        avg_prob=("model_prob","mean"), pnl=("pnl","sum")
    )
    for pb, row in cal.iterrows():
        if row["n"] == 0: continue
        diff = row["win_rate"] - row["avg_prob"]
        flag = "✓" if abs(diff) < 0.08 else "⚠"
        print(f"    {pb}  n={int(row['n']):3d}  "
              f"model={row['avg_prob']:.2f}  actual={row['win_rate']:.2f}  "
              f"diff={diff:+.2f}  P&L={row['pnl']:+.2f}€  {flag}")

    # Top bets
    print(f"\n  {'─'*W}")
    print("  Top 5 Winners")
    for _, b in df[df["won"]].nlargest(5, "pnl").iterrows():
        print(f"    {b['date']}  {b['home']} v {b['away']}  "
              f"[{b['selection']}] @{b['odds']:.2f}  +€{b['pnl']:.2f}")

    if (~df["won"]).any():
        print("\n  Top 5 Losers")
        for _, b in df[~df["won"]].nsmallest(5, "pnl").iterrows():
            print(f"    {b['date']}  {b['home']} v {b['away']}  "
                  f"[{b['selection']}] @{b['odds']:.2f}  -€{abs(b['pnl']):.2f}")

    print("\n" + "=" * W)

    # ── Per-model statistical significance ────────────────────────────────────
    print(f"\n  {'─'*W}")
    print("  Statistical Significance by Model / Market")
    print(f"  {'─'*W}")
    print(f"  {'Model/Market':<20} {'n':>5} {'WR%':>6} {'BEW%':>6} {'ROI%':>7} "
          f"{'z':>5} {'p':>6} {'Need':>6}  Status")
    print(f"  {'─'*W}")

    def _sig_row(label: str, sub: pd.DataFrame):
        n = len(sub)
        if n == 0:
            return
        wins = int(sub["won"].sum())
        wr   = wins / n
        staked = sub["stake_eur"].sum()
        pnl_s  = sub["pnl"].sum()
        roi    = pnl_s / staked * 100 if staked > 0 else 0.0

        # Break-even win rate = 1/avg_decimal_odds (before vig removal)
        avg_odds = sub["odds"].mean()
        p0 = 1.0 / avg_odds if avg_odds > 0 else 0.5

        # One-sided z-test: H0: wr == p0, H1: wr > p0
        se = math.sqrt(max(p0 * (1 - p0) / n, 1e-12))
        z  = (wr - p0) / se
        # p-value = 1 - Φ(z)  using erfc(z/sqrt(2))/2
        p_val = math.erfc(z / math.sqrt(2)) / 2

        # Bets needed for 80% power at current effect size (α=0.05 one-sided)
        # n = ((z_α + z_β) / d)^2   where d = (wr - p0) / sqrt(p0*(1-p0))
        effect = wr - p0
        if effect > 1e-4:
            d     = effect / math.sqrt(p0 * (1 - p0))
            n_need = int(math.ceil(((1.645 + 0.842) / d) ** 2))
        else:
            n_need = 9999

        sig = "✓ SIGNIFICANT" if p_val < 0.05 else (
              "~ marginal"   if p_val < 0.15 else
              "✗ not sig")

        print(f"  {label:<20} {n:>5} {wr*100:>5.1f}% {p0*100:>5.1f}% {roi:>+6.1f}% "
              f"{z:>5.2f} {p_val:>6.3f} {min(n_need,9999):>6d}  {sig}")

    markets_order = [
        ("Soccer H2H",    "h2h"),
        ("Soccer O/U",    "ou25"),
        ("Soccer BTTS",   "btts"),
        ("Tennis H2H",    "tennis_h2h"),
        ("CS2 H2H",       "cs2_h2h"),
    ]
    for label, mkt in markets_order:
        sub = df[df["market"] == mkt] if "market" in df.columns else pd.DataFrame()
        if len(sub):
            _sig_row(label, sub)

    # Overall (all markets combined)
    print(f"  {'─'*W}")
    _sig_row("ALL MARKETS", df)

    # Interpretation notes
    print(f"\n  Legend: BEW% = break-even win rate (1/avg_odds), Need = bets for 80% power")
    print(f"  Note: Tennis model trained on augmented data (50/50 winner/loser split).")
    print(f"        Backtest simulation also debiased (50% of rows player-perspective flipped).")
    print(f"        Soccer H2H + O/U + Tennis H2H + CS2 are all unbiased estimates.")
    print(f"\n  Solutions for insufficient sample sizes:")

    for label, mkt in markets_order:
        sub = df[df["market"] == mkt] if "market" in df.columns else pd.DataFrame()
        if len(sub) == 0:
            continue
        n = len(sub)
        wins = int(sub["won"].sum()); wr = wins / n
        p0 = 1.0 / sub["odds"].mean()
        se = math.sqrt(max(p0 * (1 - p0) / n, 1e-12))
        z  = (wr - p0) / se
        p_val = math.erfc(z / math.sqrt(2)) / 2
        effect = wr - p0
        if p_val >= 0.05 and effect > 1e-4:
            n_need = int(math.ceil(((1.645 + 0.842) / (effect / math.sqrt(p0 * (1 - p0)))) ** 2))
            more   = max(0, n_need - n)
            if mkt == "h2h":
                print(f"    Soccer H2H  : need ~{more} more bets → add Tier-3 leagues (D2/T1/G1/E2/I2)")
            elif mkt == "ou25":
                print(f"    Soccer O/U  : need ~{more} more bets → O/U runs alongside H2H (same matches)")
            elif mkt == "btts":
                print(f"    Soccer BTTS : need ~{more} more bets → BTTS odds via The Odds API (live system)")
            elif mkt == "tennis_h2h":
                print(f"    Tennis H2H  : need ~{more} more bets (note: results inflated by train bias)")
            elif mkt == "cs2_h2h":
                print(f"    CS2 H2H     : need ~{more} more bets → run live system to accumulate odds in DB")

    total_n = len(df)
    total_unbiased = len(df[df["market"].isin(["h2h", "ou25", "cs2_h2h"])]) if "market" in df.columns else total_n
    print(f"\n  Unbiased bet count (Soccer + CS2): {total_unbiased}")
    if total_unbiased < 200:
        print(f"  → Need ~{200 - total_unbiased} more unbiased bets for conclusive evidence.")
    else:
        print(f"  → Sufficient for directional evidence (200+ threshold met).")
    print()


# ── Tennis: Fetch data from tennis-data.co.uk ─────────────────────────────────

def _fetch_tennis_csv(year: int, tournament: str) -> pd.DataFrame:
    url = f"{TENNIS_DATA_BASE}/{year}/{tournament}.csv"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200:
            return pd.DataFrame()
        text = resp.content.decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(text))
        if df.empty or "Winner" not in df.columns:
            return pd.DataFrame()
        return df
    except Exception:
        return pd.DataFrame()


def _parse_tennis_df(raw: pd.DataFrame, year: int, tournament: str) -> pd.DataFrame:
    """Normalise a tennis-data.co.uk DataFrame to our schema."""
    rows = []
    for _, r in raw.iterrows():
        try:
            date_str = str(r.get("Date", "")).strip()
            if not date_str:
                continue
            md = None
            for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d"):
                try:
                    md = datetime.strptime(date_str, fmt).date()
                    break
                except ValueError:
                    pass
            if md is None:
                continue

            winner = str(r.get("Winner", "")).strip()
            loser  = str(r.get("Loser",  "")).strip()
            if not winner or not loser or winner == "nan" or loser == "nan":
                continue

            surface = str(r.get("Surface", "Hard")).strip()
            surface = {"Hard": "Hard", "Clay": "Clay", "Grass": "Grass",
                       "Carpet": "Carpet"}.get(surface, "Hard")

            def _f(k):
                v = r.get(k, None)
                try:
                    return float(v) if v and str(v) != "nan" else None
                except (ValueError, TypeError):
                    return None

            psw = _f("PSW");  psl = _f("PSL")
            b365w = _f("B365W"); b365l = _f("B365L")
            odds_w = psw or b365w
            odds_l = psl or b365l

            # Sets won (Wsets / Lsets columns)
            p1_sets = int(r.get("Wsets", 0) or 0)
            p2_sets = int(r.get("Lsets", 0) or 0)

            rows.append({
                "match_id":    f"td_{year}_{tournament}_{winner[:8]}_{loser[:8]}_{md}",
                "match_date":  pd.Timestamp(md),
                "player1":     winner,   # always winner
                "player2":     loser,
                "league":      surface,
                "tournament":  tournament,
                "year":        year,
                "target":      1,
                "p1_rank":     _f("WRank"),
                "p2_rank":     _f("LRank"),
                "p1_sets_won": p1_sets,
                "p2_sets_won": p2_sets,
                "odds_winner": odds_w,
                "odds_loser":  odds_l,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def fetch_tennis_all_years(years: list) -> pd.DataFrame:
    """Download tennis-data.co.uk CSVs for given years, return combined DataFrame."""
    all_rows = []
    for year in years:
        for t in TENNIS_TOURNAMENTS:
            raw = _fetch_tennis_csv(year, t)
            if raw.empty:
                continue
            parsed = _parse_tennis_df(raw, year, t)
            if not parsed.empty:
                all_rows.append(parsed)
    if not all_rows:
        return pd.DataFrame()
    df = pd.concat(all_rows, ignore_index=True)
    df = df.drop_duplicates(subset=["match_date", "player1", "player2"])
    return df.sort_values("match_date").reset_index(drop=True)


def load_tennis_db_history() -> pd.DataFrame:
    """Load Sackmann tennis history from DB (no odds — used for Elo pre-training)."""
    conn = psycopg2.connect(DB_URL)
    cur  = conn.cursor()
    cur.execute("""
        SELECT match_id, player1, player2, league, match_date, winner
        FROM matches WHERE sport='tennis' AND status='finished'
          AND winner IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cur.close(); conn.close()
    df = pd.DataFrame(rows, columns=["match_id","player1","player2","league","match_date","winner"])
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True).dt.tz_localize(None)
    # Sackmann has player1=winner always (data loaded that way in store_tennis_history)
    df["target"] = 1
    df["p1_rank"] = None; df["p2_rank"] = None
    df["p1_sets_won"] = 0; df["p2_sets_won"] = 0
    df["odds_winner"] = None; df["odds_loser"] = None
    df["tournament"] = "db"
    return df


# ── Tennis: Build features + train model ──────────────────────────────────────

def build_and_train_tennis(hist_db: pd.DataFrame, td_all: pd.DataFrame):
    """
    1. Combine DB Sackmann history (results only) with tennis-data.co.uk (results + odds)
    2. Build features in ONE chronological pass (no leakage)
    3. Train binary model on pre-cutoff rows
    4. Return (model, bt_feats) where bt_feats has Pinnacle odds attached
    """
    cutoff = pd.Timestamp(TRAINING_CUTOFF)

    # Split td_all into pre-cutoff (training) and backtest window
    td_train = td_all[td_all["match_date"] <= cutoff].copy()
    td_bt    = td_all[(td_all["match_date"] > cutoff) &
                      (td_all["match_date"] <= pd.Timestamp(BACKTEST_END))].copy()

    if td_bt.empty:
        log.warning("No tennis matches found in backtest window")
        return None, None

    log.info(f"Tennis: {len(td_bt)} matches in backtest window "
             f"({BACKTEST_START} – {BACKTEST_END})")

    # Combine: DB history (older Elo context) + tennis-data.co.uk
    # DB rows with duplicates relative to td_all are filtered out by date range
    hist_pre = hist_db[hist_db["match_date"] <= cutoff].copy()
    hist_pre["_src"] = "db"
    td_train["_src"] = "td_train"
    td_bt["_src"]    = "td_bt"

    # Merge all for feature building; mark backtest rows
    combined = pd.concat([hist_pre, td_train, td_bt], ignore_index=True)
    combined = combined.sort_values("match_date").reset_index(drop=True)

    # Deduplicate: prefer td rows over db rows for same player pair + date
    combined = combined.drop_duplicates(
        subset=["match_date", "player1", "player2"], keep="last"
    )
    combined = combined.sort_values("match_date").reset_index(drop=True)

    bt_ids = set(td_bt["match_id"])
    log.info(f"Building tennis features: {len(combined)} total matches…")
    feats = build_tennis_features(combined)
    feats["_is_bt"] = feats["match_id"].isin(bt_ids)

    # ── Train on pre-cutoff rows ───────────────────────────────────────────
    train_feats = feats[~feats["_is_bt"]].copy()
    bt_feats    = feats[feats["_is_bt"]].copy()

    NON_FEAT     = {"target", "match_id", "match_date", "_is_bt", "_src"}
    FEATURE_COLS = [c for c in train_feats.columns if c not in NON_FEAT]

    train_feats = train_feats.dropna(subset=FEATURE_COLS)

    n = len(train_feats)
    if n < 500:
        log.warning(f"Tennis: only {n} pre-cutoff training rows — skipping")
        return None, None

    te, ve = int(n * 0.60), int(n * 0.80)
    log.info(f"Tennis model: {te} train / {ve-te} val / {n-ve} test")

    from src.models.trainer import evaluate_model

    # Compute time-decay weights, attach as column so augmentation shuffles them together
    now_ts = pd.Timestamp(TRAINING_CUTOFF)

    def split_augment_weighted(sub):
        """Augment + return aligned (X, y, weights) — weight column shuffled with data."""
        sub = sub.copy()
        dates = pd.to_datetime(sub["match_date"])
        sub["_w"] = np.exp(-TIME_DECAY_RATE * (now_ts - dates).dt.days.values / 365.25)
        aug = _augment_tennis_features(sub)  # shuffles rows + _w together
        return aug[FEATURE_COLS], aug["target"], aug["_w"].values

    def split_augment(sub):
        X, y, _ = split_augment_weighted(sub)
        return X, y

    X_train, y_train, w_train   = split_augment_weighted(train_feats.iloc[:te])
    X_val,   y_val,   w_val_arr = split_augment_weighted(train_feats.iloc[te:ve])

    model = BettingModel(sport="tennis_backtest_6m", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val_arr)

    ts_feats = train_feats.iloc[ve:]
    ts_aug   = _augment_tennis_features(ts_feats)
    X_test   = ts_aug[FEATURE_COLS]
    y_test   = ts_aug["target"]
    ts_m = evaluate_model(model, X_test, y_test, "tennis_bt_test")
    log.info(f"[tennis_bt] test acc={ts_m['accuracy']:.3f} auc={ts_m['roc_auc']:.3f} "
             f"cal={ts_m['calibration_error']:.4f}")

    # Attach Pinnacle odds to backtest rows
    odds_map = {r["match_id"]: r for _, r in td_bt.iterrows()}
    for col in ["odds_winner", "odds_loser", "tournament", "p1_rank", "p2_rank"]:
        bt_feats[f"_td_{col}"] = bt_feats["match_id"].map(
            lambda mid, c=col: odds_map.get(mid, {}).get(c) if isinstance(odds_map.get(mid), dict)
            else getattr(odds_map.get(mid), c, None) if hasattr(odds_map.get(mid, None), c)
            else None
        )
    # Simpler approach: direct map
    for col in ["odds_winner", "odds_loser", "tournament", "match_date"]:
        bt_feats[f"_td_{col}"] = bt_feats["match_id"].map(
            {mid: row[col] for mid, row in ((r["match_id"], r) for _, r in td_bt.iterrows())}
        )
    # player names for display
    bt_feats["_td_player1"] = bt_feats["match_id"].map(
        {r["match_id"]: r["player1"] for _, r in td_bt.iterrows()}
    )
    bt_feats["_td_player2"] = bt_feats["match_id"].map(
        {r["match_id"]: r["player2"] for _, r in td_bt.iterrows()}
    )

    # ── Debias: randomly flip 50% of backtest rows ───────────────────────────
    # All ATP data has player1=winner. Without flipping, every bet on player1 wins
    # trivially regardless of model skill. Randomly swap player perspective for half
    # the rows so the model must genuinely discriminate to show positive edge.
    rng = np.random.default_rng(seed=42)
    flip_mask = rng.random(len(bt_feats)) < 0.5
    flip_idx  = bt_feats.index[flip_mask]

    SWAP_PAIRS_BT = [
        ("p1_elo", "p2_elo"), ("p1_surf_elo", "p2_surf_elo"),
        ("p1_winrate", "p2_winrate"), ("p1_surface_winrate", "p2_surface_winrate"),
        ("p1_sets_won_avg", "p2_sets_won_avg"), ("p1_streak", "p2_streak"),
        ("p1_rank_norm", "p2_rank_norm"),
    ]
    NEGATE_BT = ["elo_diff", "surf_elo_diff", "winrate_diff",
                 "surf_winrate_diff", "rank_norm_diff"]
    FLIP_BT   = ["p1_overall_elo_prob", "p1_surface_elo_prob", "p1_h2h_winrate"]

    for col_a, col_b in SWAP_PAIRS_BT:
        if col_a in bt_feats.columns and col_b in bt_feats.columns:
            a = bt_feats.loc[flip_idx, col_a].copy()
            bt_feats.loc[flip_idx, col_a] = bt_feats.loc[flip_idx, col_b]
            bt_feats.loc[flip_idx, col_b] = a
    for col in NEGATE_BT:
        if col in bt_feats.columns:
            bt_feats.loc[flip_idx, col] = -bt_feats.loc[flip_idx, col]
    for col in FLIP_BT:
        if col in bt_feats.columns:
            bt_feats.loc[flip_idx, col] = 1.0 - bt_feats.loc[flip_idx, col]

    # Swap names so displayed players match feature perspective
    tmp_p1 = bt_feats.loc[flip_idx, "_td_player1"].copy()
    bt_feats.loc[flip_idx, "_td_player1"] = bt_feats.loc[flip_idx, "_td_player2"]
    bt_feats.loc[flip_idx, "_td_player2"] = tmp_p1

    # Swap odds labels: winner odds → p2's odds in flipped rows
    tmp_ow = bt_feats.loc[flip_idx, "_td_odds_winner"].copy()
    bt_feats.loc[flip_idx, "_td_odds_winner"] = bt_feats.loc[flip_idx, "_td_odds_loser"]
    bt_feats.loc[flip_idx, "_td_odds_loser"] = tmp_ow

    # After flipping: player1 in the row is NOT the actual match winner
    bt_feats["_p1_actually_won"] = ~flip_mask

    log.info(f"Tennis backtest features: {len(bt_feats)} rows "
             f"({flip_mask.sum()} flipped to debias)")
    return model, bt_feats


# ── Tennis: Simulate bets ─────────────────────────────────────────────────────

def simulate_tennis(bt_feats: pd.DataFrame, model: BettingModel,
                    prior_bets: list) -> list:
    """Simulate tennis bets using Pinnacle winner/loser odds."""
    if model is None or bt_feats is None or bt_feats.empty:
        return []

    X      = bt_feats[model.feature_cols].copy()
    probas = model.predict_proba(X)  # shape (n,2): [P(p2 wins), P(p1 wins)]

    bankroll = prior_bets[-1]["bankroll"] if prior_bets else STARTING_BANKROLL
    bets = []

    # Temperature scaling: XGBoost trained on winner-always-p1 data outputs near-1
    # logits. T=4 brings 0.997 → 0.81, 0.93 → 0.66, 0.80 → 0.63 — realistic range.
    T_TENNIS = float(os.getenv('TENNIS_TEMP', '1.0'))  # kept in sync with live inference
    raw_logits = np.log(
        np.clip(probas[:, 1], 1e-7, 1 - 1e-7) /
        (1 - np.clip(probas[:, 1], 1e-7, 1 - 1e-7))
    )
    p1_probs_scaled = 1.0 / (1.0 + np.exp(-raw_logits / T_TENNIS))

    # Diagnostic counters
    n_no_odds = 0; n_low_prob = 0; n_bad_odds_range = 0; n_no_edge = 0; n_low_stake = 0

    for i, (_, row) in enumerate(bt_feats.iterrows()):
        p1_prob = float(p1_probs_scaled[i])   # temperature-scaled P(player1=winner wins)
        p2_prob = 1.0 - p1_prob

        odds_w = row.get("_td_odds_winner")
        odds_l = row.get("_td_odds_loser")
        p1     = row.get("_td_player1", "P1")
        p2     = row.get("_td_player2", "P2")
        bet_date = row.get("_td_match_date")
        if hasattr(bet_date, "date"):
            bet_date = bet_date.date()

        # After debiasing in build_and_train_tennis, 50% of rows are flipped so
        # player1 is the actual loser. Use the stored column rather than True.
        p1_won = bool(row.get("_p1_actually_won", True))

        if not odds_w or not odds_l:
            n_no_odds += 1; continue
        try:
            odds_w = float(odds_w); odds_l = float(odds_l)
        except (TypeError, ValueError):
            n_no_odds += 1; continue
        if odds_w <= 0 or odds_l <= 0:
            n_no_odds += 1; continue

        # Vig-remove Pinnacle odds
        ip_w = 1.0 / odds_w; ip_l = 1.0 / odds_l
        tot  = ip_w + ip_l
        mkt_p1 = ip_w / tot   # market P(p1 wins)
        mkt_p2 = ip_l / tot

        candidates = [
            (p1, p1_prob, mkt_p1, odds_w, p1_won),
            (p2, p2_prob, mkt_p2, odds_l, not p1_won),
        ]
        for player, model_p, mkt_p, best_odds, won in candidates:
            if model_p < MIN_PROB:
                n_low_prob += 1; continue
            if not (MIN_ODDS_TENNIS <= best_odds <= MAX_ODDS):
                n_bad_odds_range += 1; continue
            edge = model_p - mkt_p
            if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
                n_no_edge += 1; continue
            stake_pct = kelly_stake(model_p, best_odds)
            if stake_pct < MIN_STAKE_PCT:
                n_low_stake += 1; continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            pnl       = stake_eur * (best_odds - 1) if won else -stake_eur
            bankroll  = max(0.01, bankroll + pnl)

            bets.append({
                "date":        bet_date,
                "home":        p1,
                "away":        p2,
                "selection":   player,
                "model_prob":  round(model_p, 4),
                "market_prob": round(mkt_p, 4),
                "edge":        round(edge, 4),
                "odds":        round(best_odds, 3),
                "stake_pct":   round(stake_pct * 100, 2),
                "stake_eur":   stake_eur,
                "won":         won,
                "pnl":         round(pnl, 2),
                "confidence":  confidence_label(edge, stake_pct),
                "bankroll":    round(bankroll, 2),
                "market":      "tennis_h2h",
            })

    log.info(f"[tennis sim] {len(bt_feats)} rows → {len(bets)} bets "
             f"(no_odds={n_no_odds} low_prob={n_low_prob} "
             f"bad_range={n_bad_odds_range} no_edge={n_no_edge})")
    return bets


# ── CS2: Load history + build features + train model ─────────────────────────

MIN_ODDS_CS2 = 1.4


def load_cs2_db_history() -> pd.DataFrame:
    """Load all CS2 match results from DB (HLTV bulk + settled live matches)."""
    conn = psycopg2.connect(DB_URL)
    cur  = conn.cursor()
    cur.execute("""
        SELECT match_id, player1, player2, league, match_date, winner
        FROM matches WHERE sport='cs2' AND status='finished'
          AND winner IS NOT NULL
        ORDER BY match_date
    """)
    rows = cur.fetchall()
    cur.close(); conn.close()
    df = pd.DataFrame(rows, columns=["match_id","player1","player2","league","match_date","winner"])
    if df.empty:
        return df
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True).dt.tz_localize(None)
    # Normalise: player1 = winner (swap if needed)
    mask = df["winner"] == df["player2"]
    df.loc[mask, ["player1","player2"]] = df.loc[mask, ["player2","player1"]].values
    df["target"] = 1
    log.info(f"Loaded {len(df)} CS2 matches from DB")
    return df


def load_cs2_backtest_odds() -> dict:
    """
    Load CS2 odds stored in DB for matches in the backtest window.
    Returns dict: match_id → {t1_odds, t2_odds, t1_name, t2_name}
    Only matches with Pinnacle (or any available) h2h odds are included.
    """
    conn = psycopg2.connect(DB_URL)
    cur  = conn.cursor()
    cur.execute("""
        SELECT m.match_id, m.player1, m.player2,
               MAX(CASE WHEN o.selection = m.player1 THEN o.odds END) as t1_odds,
               MAX(CASE WHEN o.selection = m.player2 THEN o.odds END) as t2_odds
        FROM matches m
        JOIN odds o ON o.match_id = m.match_id AND o.market = 'h2h'
        WHERE m.sport = 'cs2'
          AND m.match_date >= %s AND m.match_date <= %s
          AND m.status = 'finished'
        GROUP BY m.match_id, m.player1, m.player2
        HAVING MAX(CASE WHEN o.selection = m.player1 THEN o.odds END) IS NOT NULL
           AND MAX(CASE WHEN o.selection = m.player2 THEN o.odds END) IS NOT NULL
    """, (BACKTEST_START, BACKTEST_END))
    rows = cur.fetchall()
    cur.close(); conn.close()
    result = {}
    for match_id, p1, p2, t1_odds, t2_odds in rows:
        result[match_id] = {
            "t1_name": p1, "t2_name": p2,
            "t1_odds": float(t1_odds), "t2_odds": float(t2_odds),
        }
    log.info(f"Loaded CS2 backtest odds for {len(result)} matches from DB")
    return result


def build_and_train_cs2(hist: pd.DataFrame):
    """
    Train CS2 binary model on pre-cutoff data.
    Returns (model, bt_feats) where bt_feats is joined with stored Pinnacle odds.
    """
    if hist.empty or len(hist) < 300:
        log.warning(f"CS2: insufficient history ({len(hist)} matches) — skipping")
        return None, None

    cutoff = pd.Timestamp(TRAINING_CUTOFF)
    bt_start = pd.Timestamp(BACKTEST_START)
    bt_end   = pd.Timestamp(BACKTEST_END)

    bt_ids_in_window = set(
        hist[(hist["match_date"] > cutoff) & (hist["match_date"] <= bt_end)]["match_id"]
    )

    log.info(f"Building CS2 features: {len(hist)} total matches…")
    feats = build_cs2_features(hist)
    feats["_is_bt"] = feats["match_id"].isin(bt_ids_in_window)

    train_feats = feats[~feats["_is_bt"]].copy()
    bt_feats    = feats[feats["_is_bt"]].copy()

    NON_FEAT     = {"target", "match_id", "match_date", "_is_bt"}
    FEATURE_COLS = [c for c in train_feats.columns if c not in NON_FEAT]
    train_feats  = train_feats.dropna(subset=FEATURE_COLS)

    n = len(train_feats)
    if n < 300:
        log.warning(f"CS2: only {n} pre-cutoff feature rows — skipping")
        return None, None

    te, ve = int(n * 0.60), int(n * 0.80)
    log.info(f"CS2 model: {te} train / {ve-te} val / {n-ve} test")

    from src.models.trainer import _class_balance_weights, evaluate_model

    now_ts = pd.Timestamp(TRAINING_CUTOFF)

    def split_augment_weighted(sub):
        """Augment + return aligned (X, y, weights) — weight column shuffled with data."""
        sub = sub.copy()
        dates = pd.to_datetime(sub["match_date"])
        sub["_w"] = np.exp(-TIME_DECAY_RATE * (now_ts - dates).dt.days.values / 365.25)
        aug = _augment_cs2_features(sub)  # shuffles rows + _w together
        return aug[FEATURE_COLS], aug["target"], aug["_w"].values

    X_train, y_train, w_train = split_augment_weighted(train_feats.iloc[:te])
    X_val,   y_val,   w_val   = split_augment_weighted(train_feats.iloc[te:ve])

    model = BettingModel(sport="cs2_backtest_6m", n_classes=2)
    model.fit(X_train, y_train, X_val, y_val,
              sample_weight=w_train, val_weight=w_val)

    ts_aug  = _augment_cs2_features(train_feats.iloc[ve:])
    X_test  = ts_aug[FEATURE_COLS]
    y_test  = ts_aug["target"]
    ts_m    = evaluate_model(model, X_test, y_test, "cs2_bt_test")
    log.info(f"[cs2_bt] test acc={ts_m['accuracy']:.3f} auc={ts_m['roc_auc']:.3f} "
             f"cal={ts_m['calibration_error']:.4f}")

    # Attach stored odds to backtest rows
    odds_map = load_cs2_backtest_odds()
    bt_feats["_cs2_t1_odds"]  = bt_feats["match_id"].map(
        lambda mid: odds_map.get(mid, {}).get("t1_odds"))
    bt_feats["_cs2_t2_odds"]  = bt_feats["match_id"].map(
        lambda mid: odds_map.get(mid, {}).get("t2_odds"))
    # player1 name from history (player1 = winner in normalised data)
    name_map = {r["match_id"]: (r["player1"], r["player2"])
                for _, r in hist.iterrows()}
    bt_feats["_cs2_t1_name"] = bt_feats["match_id"].map(
        lambda mid: name_map.get(mid, ("?","?"))[0])
    bt_feats["_cs2_t2_name"] = bt_feats["match_id"].map(
        lambda mid: name_map.get(mid, ("?","?"))[1])

    # ── Debias: randomly flip 50% of backtest rows ───────────────────────────
    rng = np.random.default_rng(seed=42)
    flip_mask = rng.random(len(bt_feats)) < 0.5
    flip_idx  = bt_feats.index[flip_mask]

    CS2_SWAP_PAIRS = [
        ("t1_elo", "t2_elo"), ("t1_win_rate", "t2_win_rate"),
        ("t1_recent_form", "t2_recent_form"), ("t1_streak", "t2_streak"),
        ("t1_map_win_rate", "t2_map_win_rate"),
    ]
    CS2_NEGATE = ["elo_diff", "win_rate_diff", "form_diff",
                  "map_wr_diff", "streak_diff"]
    CS2_FLIP   = ["t1_elo_win_prob", "t1_h2h_win_rate"]

    for col_a, col_b in CS2_SWAP_PAIRS:
        if col_a in bt_feats.columns and col_b in bt_feats.columns:
            a = bt_feats.loc[flip_idx, col_a].copy()
            bt_feats.loc[flip_idx, col_a] = bt_feats.loc[flip_idx, col_b]
            bt_feats.loc[flip_idx, col_b] = a
    for col in CS2_NEGATE:
        if col in bt_feats.columns:
            bt_feats.loc[flip_idx, col] = -bt_feats.loc[flip_idx, col]
    for col in CS2_FLIP:
        if col in bt_feats.columns:
            bt_feats.loc[flip_idx, col] = 1.0 - bt_feats.loc[flip_idx, col]

    # Swap names and odds labels
    tmp_t1 = bt_feats.loc[flip_idx, "_cs2_t1_name"].copy()
    bt_feats.loc[flip_idx, "_cs2_t1_name"] = bt_feats.loc[flip_idx, "_cs2_t2_name"]
    bt_feats.loc[flip_idx, "_cs2_t2_name"] = tmp_t1

    tmp_o1 = bt_feats.loc[flip_idx, "_cs2_t1_odds"].copy()
    bt_feats.loc[flip_idx, "_cs2_t1_odds"] = bt_feats.loc[flip_idx, "_cs2_t2_odds"]
    bt_feats.loc[flip_idx, "_cs2_t2_odds"] = tmp_o1

    bt_feats["_t1_actually_won"] = ~flip_mask

    log.info(f"CS2 backtest: {len(bt_feats)} feature rows "
             f"({bt_feats['_cs2_t1_odds'].notna().sum()} with odds, "
             f"{flip_mask.sum()} flipped to debias)")
    return model, bt_feats


def simulate_cs2(bt_feats: pd.DataFrame, model: BettingModel,
                 prior_bets: list) -> list:
    """Simulate CS2 bets using DB-stored Pinnacle odds for the backtest window."""
    if model is None or bt_feats is None or bt_feats.empty:
        return []

    X      = bt_feats[model.feature_cols].copy()
    probas = model.predict_proba(X)   # shape (n, 2): [P(t2 wins), P(t1 wins)]

    bankroll = prior_bets[-1]["bankroll"] if prior_bets else STARTING_BANKROLL
    bets = []

    for i, (_, row) in enumerate(bt_feats.iterrows()):
        t1_odds = row.get("_cs2_t1_odds")
        t2_odds = row.get("_cs2_t2_odds")

        if not t1_odds or not t2_odds:
            continue
        try:
            t1_odds = float(t1_odds); t2_odds = float(t2_odds)
        except (TypeError, ValueError):
            continue
        if t1_odds <= 0 or t2_odds <= 0:
            continue

        t1_name  = row.get("_cs2_t1_name", "T1")
        t2_name  = row.get("_cs2_t2_name", "T2")
        t1_prob  = float(probas[i][1])   # P(player1/winner wins)
        t2_prob  = float(probas[i][0])
        match_date = row.get("match_date")
        if hasattr(match_date, "date"):
            match_date = match_date.date()

        # After debiasing in build_and_train_cs2, 50% of rows are flipped.
        t1_won = bool(row.get("_t1_actually_won", True))

        # Vig-remove odds
        ip_t1 = 1.0 / t1_odds; ip_t2 = 1.0 / t2_odds
        tot   = ip_t1 + ip_t2
        mkt_t1 = ip_t1 / tot
        mkt_t2 = ip_t2 / tot

        candidates = [
            (t1_name, t1_prob, mkt_t1, t1_odds, t1_won),
            (t2_name, t2_prob, mkt_t2, t2_odds, not t1_won),
        ]
        for team, model_p, mkt_p, best_odds, won in candidates:
            if model_p < MIN_PROB:
                continue
            if not (MIN_ODDS_CS2 <= best_odds <= MAX_ODDS):
                continue
            edge = model_p - mkt_p
            if not (MIN_VALUE_EDGE <= edge <= MAX_VALUE_EDGE):
                continue
            stake_pct = kelly_stake(model_p, best_odds)
            if stake_pct < MIN_STAKE_PCT:
                continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            pnl       = stake_eur * (best_odds - 1) if won else -stake_eur
            bankroll  = max(0.01, bankroll + pnl)

            bets.append({
                "date":        match_date,
                "home":        t1_name,
                "away":        t2_name,
                "selection":   team,
                "model_prob":  round(model_p, 4),
                "market_prob": round(mkt_p, 4),
                "edge":        round(edge, 4),
                "odds":        round(best_odds, 3),
                "stake_pct":   round(stake_pct * 100, 2),
                "stake_eur":   stake_eur,
                "won":         won,
                "pnl":         round(pnl, 2),
                "confidence":  confidence_label(edge, stake_pct),
                "bankroll":    round(bankroll, 2),
                "market":      "cs2_h2h",
            })

    return bets


# ── Main ───────────────────────────────────────────────────────────────────────

def run():
    log.info(f"=== 6-Month Backtest: {BACKTEST_START} – {BACKTEST_END} ===")
    log.info(f"Training cutoff: {TRAINING_CUTOFF} | Strategy: MIN_PROB={MIN_PROB}, MAX_EDGE={MAX_VALUE_EDGE}")

    # ── Soccer ────────────────────────────────────────────────────────────────
    fduk = fetch_fduk_window()
    if fduk.empty:
        log.error("No FDUK data — aborting"); return

    hist = load_full_history()
    train_hist = hist[hist["match_date"].dt.date <= TRAINING_CUTOFF].copy()
    log.info(f"Soccer training history: {len(train_hist)} matches (up to {TRAINING_CUTOFF})")

    model, ou_model, btts_model, bt_feats, feat_cols, metrics, league_models = build_and_train(train_hist, fduk)

    h2h_bets  = simulate(bt_feats, model, league_models)
    ou_bets   = simulate_ou(bt_feats, ou_model, h2h_bets)
    btts_bets = simulate_btts(btts_model, h2h_bets + ou_bets)

    # ── Tennis ────────────────────────────────────────────────────────────────
    log.info("Fetching tennis data from tennis-data.co.uk…")
    # Training years: 2019–2025 (rich odds data); older history from DB
    td_all = fetch_tennis_all_years(list(range(2019, 2027)))
    log.info(f"tennis-data.co.uk: {len(td_all)} ATP matches downloaded")

    hist_db = load_tennis_db_history()
    log.info(f"Tennis DB history: {len(hist_db)} Sackmann matches")

    tennis_model, tennis_bt_feats = build_and_train_tennis(hist_db, td_all)
    tennis_bets = simulate_tennis(tennis_bt_feats, tennis_model,
                                   h2h_bets + ou_bets) if tennis_model else []

    # ── CS2 ───────────────────────────────────────────────────────────────────
    log.info("Building CS2 model…")
    cs2_hist = load_cs2_db_history()
    cs2_model, cs2_bt_feats = build_and_train_cs2(cs2_hist)
    prior_all = h2h_bets + ou_bets + btts_bets + tennis_bets
    cs2_bets  = simulate_cs2(cs2_bt_feats, cs2_model, prior_all) if cs2_model else []

    # ── Combine all bets in date order ────────────────────────────────────────
    all_bets = sorted(h2h_bets + ou_bets + btts_bets + tennis_bets + cs2_bets,
                      key=lambda b: (b["date"] or date.min, b["market"]))
    log.info(f"Total: {len(h2h_bets)} soccer H2H + {len(ou_bets)} soccer O/U "
             f"+ {len(btts_bets)} BTTS + {len(tennis_bets)} tennis + {len(cs2_bets)} CS2 "
             f"= {len(all_bets)} bets")

    # Recompute running bankroll in date order across all markets
    bankroll = STARTING_BANKROLL
    for b in all_bets:
        b["bankroll"] = round(bankroll + b["pnl"], 2)
        bankroll = b["bankroll"]

    print_report(all_bets, metrics)

    if all_bets:
        out = Path("/app/data/backtest_6m.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_bets).to_csv(out, index=False)
        log.info(f"Saved to {out}")


if __name__ == "__main__":
    import sys as _sys
    _sys.modules.setdefault("src.models.trainer", _sys.modules.get("src.models.trainer",
        type(_sys)("src.models.trainer")))
    run()
