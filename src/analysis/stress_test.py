"""
stress_test.py — Complete stress test for the value-betting model

Sections
--------
1. Multi-period walk-forward  (5 periods × 6 months, Oct 2023 – Apr 2026)
2. Threshold sensitivity grid  (MIN_EDGE × MIN_PROB — bets/mo, WR, ROI, MaxDD)
3. Kelly / stake-cap curve     (growth vs risk for 8 stake configurations)
4. Monte Carlo simulation      (10 000 bootstrap paths, ruin / drawdown risk)
5. Statistical significance    (binomial test, Wilson CI on win rate)

Run:
  docker compose run --rm api python /app/src/analysis/stress_test.py
"""

import io, csv, sys, os, logging, math
from datetime import date, datetime, timedelta
from itertools import product

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest, norm

sys.path.insert(0, "/app")

from src.models.features import build_soccer_features
from src.models.trainer import BettingModel, evaluate_model
from src.analysis.backtest_6m import (
    FDUK_LEAGUES, RESULT_MAP, TIME_DECAY_RATE, STARTING_BANKROLL, MAX_ODDS,
    implied_prob, remove_vig, load_full_history,
    build_name_index, resolve_team, FDUK_BASE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Five non-overlapping 6-month windows ────────────────────────────────────────
# (label, train_cutoff, bt_start, bt_end, fduk_seasons)
PERIODS = [
    ("Oct23-Apr24", date(2023,10, 3), date(2023,10, 4), date(2024, 4, 3), ["2324"]),
    ("Apr24-Oct24", date(2024, 4, 3), date(2024, 4,  4), date(2024,10, 3), ["2324","2425"]),
    ("Oct24-Apr25", date(2024,10, 3), date(2024,10, 4), date(2025, 4, 3), ["2425"]),
    ("Apr25-Oct25", date(2025, 4, 3), date(2025, 4,  4), date(2025,10, 3), ["2425","2526"]),
    ("Oct25-Apr26", date(2025,10, 3), date(2025,10, 4), date(2026, 4, 3), ["2526"]),
]

# ── Default strategy parameters ────────────────────────────────────────────────
DEFAULT_MIN_EDGE  = 0.04
DEFAULT_MIN_PROB  = 0.65
DEFAULT_MAX_EDGE  = 0.10   # relaxed from 0.08 for grid scan; production uses 0.08
DEFAULT_MIN_ODDS  = 1.5
DEFAULT_KELLY     = 0.25
DEFAULT_MAX_STAKE = 0.03
DEFAULT_MIN_STAKE = 0.005
MIN_LEAGUE_SAMPLES = 300


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — Data helpers
# ═══════════════════════════════════════════════════════════════════════════════

def kelly_size(prob: float, odds: float, kelly_frac: float, max_stake: float) -> float:
    b = odds - 1.0
    if b <= 0:
        return 0.0
    return max(0.0, min(kelly_frac * (b * prob - (1 - prob)) / b, max_stake))


def fetch_fduk_period(bt_start: date, bt_end: date, seasons: list) -> pd.DataFrame:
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
                    md = None
                    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
                        try: md = datetime.strptime(date_str, fmt).date(); break
                        except ValueError: pass
                    if md is None or not (bt_start <= md <= bt_end):
                        continue

                    def _f(k):
                        v = row.get(k, "").strip()
                        try: return float(v) if v else None
                        except: return None

                    psch = _f("PSCH") or _f("PSH")  or _f("B365H")
                    pscd = _f("PSCD") or _f("PSD")  or _f("B365D")
                    psca = _f("PSCA") or _f("PSA")  or _f("B365A")
                    if not (psch and pscd and psca and psch > 0 and ftr in RESULT_MAP):
                        continue
                    hs = int(fthg) if fthg.isdigit() else None
                    aws = int(ftag) if ftag.isdigit() else None

                    rows.append({
                        "div": div, "league": league,
                        "match_date": pd.Timestamp(md),
                        "home_fduk": home, "away_fduk": away,
                        "home_score": hs, "away_score": aws, "ftr": ftr,
                        "odds_home": psch, "odds_draw": pscd, "odds_away": psca,
                    })
            except Exception as e:
                log.warning(f"fetch {season}/{div}: {e}")

    df = pd.DataFrame(rows).drop_duplicates(
        subset=["league", "match_date", "home_fduk", "away_fduk"])
    log.info(f"  FDUK {bt_start}–{bt_end}: {len(df)} matches")
    return df.sort_values("match_date").reset_index(drop=True)


def build_period_model(hist: pd.DataFrame, fduk: pd.DataFrame, cutoff: date):
    """
    Train combined + per-league models on data before `cutoff`.
    Returns (model, league_models, bt_feats, ts_metrics).
    bt_feats has _fduk_* columns attached.
    """
    name_idx = build_name_index(hist)
    bt_rows = []
    for _, row in fduk.iterrows():
        hs = row.get("home_score"); aws = row.get("away_score")
        bt_rows.append({
            "match_id":              f"bt_{row['home_fduk']}_{row['away_fduk']}_{row['match_date'].date()}",
            "home_team":             resolve_team(row["home_fduk"], name_idx),
            "away_team":             resolve_team(row["away_fduk"], name_idx),
            "league":                row["league"],
            "match_date":            row["match_date"],
            "home_score":            int(hs) if hs is not None else 0,
            "away_score":            int(aws) if aws is not None else 0,
            "home_shots_on_target":  None,
            "away_shots_on_target":  None,
        })
    bt_df = pd.DataFrame(bt_rows)

    hist_c = hist.copy(); hist_c["_split"] = "history"
    bt_df["_split"] = "backtest"
    combined = pd.concat([hist_c, bt_df], ignore_index=True
                         ).sort_values("match_date").reset_index(drop=True)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = build_soccer_features(combined)

    bt_ids = set(bt_df["match_id"])
    feats["_is_bt"] = feats["match_id"].isin(bt_ids)

    train_feats = feats[~feats["_is_bt"]].copy()
    NON_FEAT = {"target", "match_id", "match_date", "_is_bt", "_split"}
    FEAT_COLS = [c for c in train_feats.columns if c not in NON_FEAT]
    train_feats = train_feats.dropna(
        subset=[c for c in FEAT_COLS if c not in ("home_sot_ratio", "away_sot_ratio")]
    )

    now = pd.Timestamp(cutoff)
    age_y   = (now - pd.to_datetime(train_feats["match_date"])).dt.days / 365.25
    weights = np.exp(-TIME_DECAY_RATE * age_y.values)

    n = len(train_feats)
    te, ve = int(n * 0.60), int(n * 0.80)
    log.info(f"  Combined model: {te} train / {ve-te} val / {n-ve} test")

    from src.models.trainer import _class_balance_weights
    y_tr_c = train_feats["target"].iloc[:te]
    y_vl_c = train_feats["target"].iloc[te:ve]
    model = BettingModel(sport=f"bt_combined_{cutoff}", n_classes=3)
    model.fit(
        train_feats[FEAT_COLS].iloc[:te], y_tr_c,
        train_feats[FEAT_COLS].iloc[te:ve], y_vl_c,
        sample_weight=weights[:te] * _class_balance_weights(y_tr_c),
        val_weight=weights[te:ve] * _class_balance_weights(y_vl_c),
    )
    ts_m = evaluate_model(model, train_feats[FEAT_COLS].iloc[ve:],
                          train_feats["target"].iloc[ve:], "test")
    log.info(f"  combined → auc={ts_m['roc_auc']:.3f}  cal={ts_m['calibration_error']:.4f}")

    # Per-league models
    league_models: dict = {}
    for league_key in FDUK_LEAGUES.values():
        league_ids = set(combined[combined["league"] == league_key]["match_id"])
        lf = train_feats[train_feats["match_id"].isin(league_ids)].copy()
        if len(lf) < MIN_LEAGUE_SAMPLES:
            continue
        nl = len(lf)
        te_l, ve_l = int(nl * 0.60), int(nl * 0.80)
        w_l = np.exp(-TIME_DECAY_RATE * (
            (now - pd.to_datetime(lf["match_date"])).dt.days / 365.25).values)
        ly_tr_l = lf["target"].iloc[:te_l]
        ly_vl_l = lf["target"].iloc[te_l:ve_l]
        lm = BettingModel(sport=f"bt_{league_key}_{cutoff}", n_classes=3)
        lm.fit(
            lf[FEAT_COLS].iloc[:te_l], ly_tr_l,
            lf[FEAT_COLS].iloc[te_l:ve_l], ly_vl_l,
            sample_weight=w_l[:te_l] * _class_balance_weights(ly_tr_l),
            val_weight=w_l[te_l:ve_l] * _class_balance_weights(ly_vl_l),
        )
        lm_ts = evaluate_model(lm, lf[FEAT_COLS].iloc[ve_l:],
                               lf["target"].iloc[ve_l:], league_key)
        log.info(f"  {league_key:42s} n={nl}  auc={lm_ts['roc_auc']:.3f}")
        league_models[league_key] = lm

    # Attach FDUK odds to backtest rows
    bt_feats = feats[feats["_is_bt"]].copy()
    odds_map = {
        f"bt_{r['home_fduk']}_{r['away_fduk']}_{r['match_date'].date()}": r
        for _, r in fduk.iterrows()
    }
    for col in ["odds_home","odds_draw","odds_away","ftr",
                "home_fduk","away_fduk","match_date","league"]:
        bt_feats[f"_fduk_{col}"] = bt_feats["match_id"].map(
            lambda mid, c=col: odds_map.get(mid, {}).get(c)
        )

    return model, league_models, bt_feats, ts_m


def prescore(bt_feats: pd.DataFrame, model: BettingModel,
             league_models: dict) -> list:
    """
    Score every row in bt_feats once; return list of (proba_array, model_used_str)
    in the same order as bt_feats.iterrows().
    """
    combined_p = model.predict_proba(bt_feats[model.feature_cols].copy())
    league_p: dict = {}
    for lk, lm in league_models.items():
        try:
            league_p[lk] = lm.predict_proba(bt_feats[lm.feature_cols].copy())
        except Exception as e:
            log.warning(f"Could not prescore {lk}: {e}")

    out = []
    for i, (_, row) in enumerate(bt_feats.iterrows()):
        lg = (row.get("_fduk_league") or "")
        if lg and lg in league_p:
            out.append((league_p[lg][i], lg))
        else:
            out.append((combined_p[i], "combined"))
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Parameterised simulator
# ═══════════════════════════════════════════════════════════════════════════════

def simulate(bt_feats: pd.DataFrame, scored: list, *,
             min_edge: float = DEFAULT_MIN_EDGE,
             max_edge: float = DEFAULT_MAX_EDGE,
             min_prob: float = DEFAULT_MIN_PROB,
             min_odds: float = DEFAULT_MIN_ODDS,
             kelly_frac: float = DEFAULT_KELLY,
             max_stake: float = DEFAULT_MAX_STAKE,
             min_stake: float = DEFAULT_MIN_STAKE,
             starting_bk: float = STARTING_BANKROLL,
             period_label: str = "") -> list:

    bankroll = starting_bk
    bets = []

    for i, (_, row) in enumerate(bt_feats.iterrows()):
        proba, model_used = scored[i]

        odds_h = row.get("_fduk_odds_home")
        odds_d = row.get("_fduk_odds_draw")
        odds_a = row.get("_fduk_odds_away")
        ftr    = row.get("_fduk_ftr")

        if not ftr or ftr not in RESULT_MAP:
            continue
        if any(v is None or (isinstance(v, float) and np.isnan(v))
               for v in [odds_h, odds_d, odds_a]):
            continue
        if not all(float(v) > 0 for v in [odds_h, odds_d, odds_a]):
            continue

        actual  = RESULT_MAP[ftr]
        vig_rem = remove_vig([implied_prob(odds_h),
                               implied_prob(odds_d),
                               implied_prob(odds_a)])
        mkt = [vig_rem[2], vig_rem[1], vig_rem[0]]   # [away, draw, home]

        outcomes = {
            2: ("home", float(proba[2]), mkt[2], float(odds_h)),
            1: ("draw", float(proba[1]), mkt[1], float(odds_d)),
            0: ("away", float(proba[0]), mkt[0], float(odds_a)),
        }

        for cls, (label, model_p, mkt_p, best_odds) in outcomes.items():
            if model_p < min_prob:                         continue
            if not (min_odds <= best_odds <= MAX_ODDS):    continue
            edge = model_p - mkt_p
            if not (min_edge <= edge <= max_edge):         continue
            stake_pct = kelly_size(model_p, best_odds, kelly_frac, max_stake)
            if stake_pct < min_stake:                      continue

            stake_eur = max(0.50, round(stake_pct * bankroll, 2))
            won       = (actual == cls)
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
                "bankroll":    round(bankroll, 2),
                "model_used":  model_used,
                "period":      period_label,
            })

    return bets


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Threshold sensitivity grid
# ═══════════════════════════════════════════════════════════════════════════════

GRID_EDGES = [0.01, 0.02, 0.03, 0.04, 0.05]
GRID_PROBS = [0.60, 0.62, 0.65, 0.67]


def threshold_grid(period_data: list) -> pd.DataFrame:
    """
    period_data: list of (bt_feats, scored, label)
    Returns a DataFrame of grid results.
    Each (min_edge, min_prob) combo is simulated across all periods
    with a FRESH bankroll (so results are comparable, not compounding).
    """
    rows = []
    total_months = len(period_data) * 6

    for min_e, min_p in product(GRID_EDGES, GRID_PROBS):
        all_bets = []
        bk = STARTING_BANKROLL                        # fresh start per combo

        for bt_feats, scored, plabel in period_data:
            pb = simulate(bt_feats, scored,
                          min_edge=min_e, min_prob=min_p, max_edge=DEFAULT_MAX_EDGE,
                          starting_bk=bk, period_label=plabel)
            if pb:
                bk = pb[-1]["bankroll"]
            all_bets.extend(pb)

        if not all_bets:
            rows.append(dict(min_edge=min_e, min_prob=min_p,
                             n_bets=0, win_rate=0, roi=0, max_dd=0,
                             per_month=0, pnl=0))
            continue

        df  = pd.DataFrame(all_bets)
        n   = len(df)
        won = df["won"].sum()
        st  = df["stake_eur"].sum()
        pnl = df["pnl"].sum()
        roi = pnl / st * 100 if st > 0 else 0
        bk_arr = np.array([STARTING_BANKROLL] + df["bankroll"].tolist())
        peaks  = np.maximum.accumulate(bk_arr)
        max_dd = float(np.max((peaks - bk_arr) / peaks * 100))

        rows.append(dict(
            min_edge=min_e, min_prob=min_p,
            n_bets=n,
            win_rate=round(won / n * 100, 1),
            roi=round(roi, 1),
            max_dd=round(max_dd, 1),
            per_month=round(n / total_months, 1),
            pnl=round(pnl, 2),
        ))

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Kelly / stake-cap curve
# ═══════════════════════════════════════════════════════════════════════════════

KELLY_CONFIGS = [
    # (display_name,    kelly_frac, max_stake)
    ("Full Kelly",         1.00,  0.15),
    ("Half Kelly",         0.50,  0.10),
    ("33% Kelly",          0.33,  0.05),
    ("25% Kelly / 5% cap", 0.25,  0.05),
    ("25% Kelly / 3% cap", 0.25,  0.03),   # ← current production setting
    ("15% Kelly / 3% cap", 0.15,  0.03),
    ("Flat 2% stake",      0.10,  0.02),
    ("Flat 1% stake",      0.05,  0.01),
]


def kelly_curve(period_data: list,
                min_edge: float = DEFAULT_MIN_EDGE,
                min_prob: float = DEFAULT_MIN_PROB) -> list:
    results = []
    for name, kf, ms in KELLY_CONFIGS:
        all_bets = []
        bk = STARTING_BANKROLL
        for bt_feats, scored, plabel in period_data:
            pb = simulate(bt_feats, scored,
                          min_edge=min_edge, min_prob=min_prob,
                          kelly_frac=kf, max_stake=ms,
                          starting_bk=bk, period_label=plabel)
            if pb:
                bk = pb[-1]["bankroll"]
            all_bets.extend(pb)

        if not all_bets:
            results.append(dict(config=name, n=0, final_bk=STARTING_BANKROLL,
                                yld=0, max_dd=0, calmar=0))
            continue

        df  = pd.DataFrame(all_bets)
        n   = len(df)
        final_bk = df["bankroll"].iloc[-1]
        yld = (final_bk - STARTING_BANKROLL) / STARTING_BANKROLL * 100
        bk_arr = np.array([STARTING_BANKROLL] + df["bankroll"].tolist())
        peaks  = np.maximum.accumulate(bk_arr)
        max_dd = float(np.max((peaks - bk_arr) / peaks * 100))
        calmar = round(yld / max_dd, 2) if max_dd > 0 else float("inf")

        results.append(dict(
            config=name, n=n,
            final_bk=round(final_bk, 2),
            yld=round(yld, 1),
            max_dd=round(max_dd, 1),
            calmar=calmar,
        ))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Monte Carlo (10 000-path bootstrap)
# ═══════════════════════════════════════════════════════════════════════════════

def monte_carlo(bets: list, n_sims: int = 10_000,
                kelly_frac: float = DEFAULT_KELLY,
                max_stake: float = DEFAULT_MAX_STAKE) -> dict:
    """
    Bootstrap-resample `bets` with replacement, replay P&L with Kelly sizing.
    Returns distribution statistics over final bankroll and max drawdown.
    """
    if not bets:
        return {}

    rng = np.random.default_rng(42)
    n   = len(bets)
    bet_arr = [(b["model_prob"], b["odds"], bool(b["won"])) for b in bets]

    final_bks = np.zeros(n_sims)
    max_dds   = np.zeros(n_sims)
    n_wins    = np.zeros(n_sims, dtype=int)

    for s in range(n_sims):
        idx  = rng.integers(0, n, size=n)
        bk   = float(STARTING_BANKROLL)
        peak = bk
        mdd  = 0.0
        wins = 0

        for j in idx:
            prob, odds, won = bet_arr[j]
            b = odds - 1.0
            if b <= 0:
                continue
            kf = max(0.0, min(kelly_frac * (b * prob - (1 - prob)) / b, max_stake))
            stake = max(0.50, kf * bk)
            pnl   = stake * b if won else -stake
            bk    = max(0.01, bk + pnl)
            if bk > peak:
                peak = bk
            dd = (peak - bk) / peak * 100
            if dd > mdd:
                mdd = dd
            if won:
                wins += 1

        final_bks[s] = bk
        max_dds[s]   = mdd
        n_wins[s]    = wins

    return {
        "n_bets":         n,
        "n_sims":         n_sims,
        "p_profit":       float((final_bks >  STARTING_BANKROLL        ).mean() * 100),
        "p_10pct":        float((final_bks >  STARTING_BANKROLL * 1.10 ).mean() * 100),
        "p_20pct":        float((final_bks >  STARTING_BANKROLL * 1.20 ).mean() * 100),
        "p_ruin_50":      float((final_bks <  STARTING_BANKROLL * 0.50 ).mean() * 100),
        "p_ruin_80":      float((final_bks <  STARTING_BANKROLL * 0.80 ).mean() * 100),
        "p_dd_10":        float((max_dds > 10).mean() * 100),
        "p_dd_20":        float((max_dds > 20).mean() * 100),
        "p5_bk":          float(np.percentile(final_bks,  5)),
        "p25_bk":         float(np.percentile(final_bks, 25)),
        "p50_bk":         float(np.percentile(final_bks, 50)),
        "p75_bk":         float(np.percentile(final_bks, 75)),
        "p95_bk":         float(np.percentile(final_bks, 95)),
        "expected_roi":   float((final_bks.mean() - STARTING_BANKROLL) / STARTING_BANKROLL * 100),
        "dd_p50":         float(np.percentile(max_dds, 50)),
        "dd_p95":         float(np.percentile(max_dds, 95)),
        "win_rate_sim":   float(n_wins.mean() / n * 100),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Statistical significance
# ═══════════════════════════════════════════════════════════════════════════════

def significance_test(bets: list) -> dict:
    """
    Binomial test: is our observed win rate significantly above market-implied?
    Null hypothesis: P(win) = avg_market_prob  (market is correctly calibrated).
    Also reports Wilson 95% CI on win rate and required sample size for 80% power.
    """
    if not bets:
        return {}

    df = pd.DataFrame(bets)
    n  = len(df)
    k  = int(df["won"].sum())
    p_obs   = k / n
    p_null  = df["market_prob"].mean()   # avg vig-free market probability

    # Two-sided binomial p-value against market-implied null
    p_val = binomtest(k, n, p_null, alternative="greater").pvalue

    # Wilson 95% confidence interval on win rate
    z   = norm.ppf(0.975)
    denom = 1 + z**2 / n
    centre = (p_obs + z**2 / (2*n)) / denom
    margin = z * math.sqrt(p_obs * (1 - p_obs) / n + z**2 / (4*n**2)) / denom
    ci_lo, ci_hi = centre - margin, centre + margin

    # Required sample size for 80% power at alpha=0.05 to detect actual edge
    # Using effect size = p_obs - p_null
    effect = p_obs - p_null
    if effect > 0:
        z_alpha = norm.ppf(0.95)   # one-tailed
        z_beta  = norm.ppf(0.80)   # 80% power
        # Sample size formula for proportion test
        p_bar = (p_obs + p_null) / 2
        n_req = int(math.ceil(
            (z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
             + z_beta * math.sqrt(p_obs * (1 - p_obs) + p_null * (1 - p_null)))**2
            / effect**2
        ))
    else:
        n_req = 9999

    return {
        "n": n, "wins": k, "p_obs": p_obs,
        "p_null": p_null, "p_val": p_val,
        "ci_lo": ci_lo, "ci_hi": ci_hi,
        "effect": effect, "n_required": n_req,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════════════════════════════════════

def print_report(period_summaries, grid_df, kelly_res, mc, sig, all_bets):
    W  = 82
    HR = "═" * W
    hr = "─" * W

    print(f"\n{HR}")
    print(f"  STRESS TEST — VALUE BETTING MODEL")
    print(f"  5-Period Walk-Forward  ·  Oct 2023 – Apr 2026  ·  30 months")
    print(HR)

    # ── 1. Per-period summary ────────────────────────────────────────────────
    print(f"\n  {'─'*78}")
    print(f"  1.  PER-PERIOD RESULTS  (MIN_EDGE={DEFAULT_MIN_EDGE:.2f}  MIN_PROB={DEFAULT_MIN_PROB:.2f})")
    print(f"  {'─'*78}")
    print(f"  {'Period':15s}  {'Matches':>8}  {'Bets':>5}  {'WR':>6}  "
          f"{'P&L':>8}  {'ROI':>7}  {'MaxDD':>7}  {'AUC':>6}")
    print(f"  {hr}")
    for p in period_summaries:
        print(f"  {p['period']:15s}  {p['matches']:>8}  {p['bets']:>5}  "
              f"{p['win_rate']:>5.0f}%  {p['pnl']:>+8.2f}€  "
              f"{p['roi']:>+6.1f}%  {p['max_dd']:>6.1f}%  {p['auc']:.3f}")
    print(f"  {hr}")
    tb = sum(p["bets"]   for p in period_summaries)
    tw = sum(p["wins"]   for p in period_summaries)
    tp = sum(p["pnl"]    for p in period_summaries)
    ts = sum(p["staked"] for p in period_summaries)
    tr = tp / ts * 100 if ts > 0 else 0
    print(f"  {'TOTAL (30 months)':15s}  {'':>8}  {tb:>5}  "
          f"{tw/tb*100:>5.0f}%  {tp:>+8.2f}€  {tr:>+6.1f}%")
    print(f"\n  → {tb/30:.1f} bets/month  ·  {tb/5:.1f} bets/period")

    # ── 2. Threshold grid ────────────────────────────────────────────────────
    print(f"\n\n  {'─'*78}")
    print(f"  2.  THRESHOLD SENSITIVITY GRID")
    print(f"      (compounding across all 5 periods; MAX_EDGE={DEFAULT_MAX_EDGE:.2f})")
    print(f"  {'─'*78}")

    min_probs = sorted(grid_df["min_prob"].unique())
    min_edges = sorted(grid_df["min_edge"].unique())

    hdr = f"  {'':22s}"
    for mp in min_probs:
        hdr += f"  PROB≥{mp:.2f}  "
    print(hdr)
    print(f"  {hr}")

    for me in min_edges:
        # Show bets/month row
        line_b = f"  EDGE≥{me:.2f}  bets/month    "
        line_r = f"            ROI           "
        line_d = f"            MaxDD         "
        for mp in min_probs:
            row = grid_df[(grid_df["min_edge"]==me) & (grid_df["min_prob"]==mp)]
            if row.empty:
                line_b += f"  {'—':>9}  "; line_r += f"  {'—':>9}  "; line_d += f"  {'—':>9}  "
                continue
            row = row.iloc[0]
            flag = " ★" if (me == DEFAULT_MIN_EDGE and mp == DEFAULT_MIN_PROB) else "  "
            line_b += f"  {row['per_month']:>6.1f}/mo{flag}"
            roi_str = f"{row['roi']:+.1f}%"
            dd_str  = f"{row['max_dd']:.1f}%"
            is_good = row["roi"] > 0 and row["n_bets"] >= 5
            line_r += f"  {roi_str:>9}  " if not is_good else f"  {roi_str:>7} ✓  "
            line_d += f"  {dd_str:>9}  "
        print(line_b)
        print(line_r)
        print(line_d)
        print()

    # Sweet spot
    profitable = grid_df[(grid_df["roi"] > 5) & (grid_df["n_bets"] >= 20)]
    if not profitable.empty:
        best = profitable.loc[profitable["n_bets"].idxmax()]
        print(f"  ★ = current production setting  "
              f"  ✓ = profitable combination")
        print(f"\n  RECOMMENDED SWEET SPOT:")
        print(f"    MIN_EDGE={best['min_edge']:.2f}  MIN_PROB={best['min_prob']:.2f}")
        print(f"    → {best['n_bets']:.0f} bets total  ({best['per_month']:.1f}/month)  "
              f"ROI={best['roi']:+.1f}%  MaxDD={best['max_dd']:.1f}%")

    # ── 3. Kelly / stake-cap curve ────────────────────────────────────────────
    print(f"\n\n  {'─'*78}")
    print(f"  3.  KELLY FRACTION / STAKE-CAP ANALYSIS")
    print(f"      (at MIN_EDGE={DEFAULT_MIN_EDGE:.2f}, MIN_PROB={DEFAULT_MIN_PROB:.2f}; all 5 periods)")
    print(f"  {'─'*78}")
    print(f"  {'Configuration':26s}  {'Bets':>5}  {'Final €':>9}  "
          f"{'Yield':>7}  {'MaxDD':>7}  {'Calmar':>8}")
    print(f"  {hr}")
    for r in kelly_res:
        current = "  ◀ current" if r["config"] == "25% Kelly / 3% cap" else ""
        print(f"  {r['config']:26s}  {r['n']:>5}  €{r['final_bk']:>8.2f}  "
              f"{r['yld']:>+6.1f}%  {r['max_dd']:>6.1f}%  {r['calmar']:>8.2f}{current}")

    # ── 4. Monte Carlo ────────────────────────────────────────────────────────
    print(f"\n\n  {'─'*78}")
    print(f"  4.  MONTE CARLO  ({mc.get('n_sims',0):,} paths — {mc.get('n_bets',0)} bets resampled)")
    print(f"  {'─'*78}")
    print(f"  Outcome probabilities")
    print(f"    P(any profit)          : {mc['p_profit']:.1f}%")
    print(f"    P(+10% gain)           : {mc['p_10pct']:.1f}%")
    print(f"    P(+20% gain)           : {mc['p_20pct']:.1f}%")
    print(f"    P(bankroll < 80%)      : {mc['p_ruin_80']:.1f}%")
    print(f"    P(bankroll < 50%)      : {mc['p_ruin_50']:.1f}%")
    print(f"    P(drawdown > 10%)      : {mc['p_dd_10']:.1f}%")
    print(f"    P(drawdown > 20%)      : {mc['p_dd_20']:.1f}%")
    print()
    print(f"  Final bankroll distribution (start €{STARTING_BANKROLL:.0f}, {mc['n_bets']} bets):")
    pct_bar = lambda v, ref=STARTING_BANKROLL: (
        "▲" if v > ref else "▼") * min(20, int(abs(v - ref) / ref * 60))
    for pct, v in [("5th pct", mc["p5_bk"]), ("25th pct", mc["p25_bk"]),
                   ("Median",  mc["p50_bk"]), ("75th pct", mc["p75_bk"]),
                   ("95th pct",mc["p95_bk"])]:
        roi_v = (v - STARTING_BANKROLL) / STARTING_BANKROLL * 100
        print(f"    {pct:9s}: €{v:7.2f}  ({roi_v:+.1f}%)  {pct_bar(v)}")
    print(f"    Expected   : €{STARTING_BANKROLL*(1+mc['expected_roi']/100):.2f}  "
          f"({mc['expected_roi']:+.1f}%)")
    print()
    print(f"  Drawdown distribution:")
    print(f"    Median max drawdown    : {mc['dd_p50']:.1f}%")
    print(f"    95th pct max drawdown  : {mc['dd_p95']:.1f}%")

    # ── 5. Statistical significance ───────────────────────────────────────────
    print(f"\n\n  {'─'*78}")
    print(f"  5.  STATISTICAL SIGNIFICANCE")
    print(f"  {'─'*78}")
    print(f"  Observed wins     : {sig['wins']}/{sig['n']}  ({sig['p_obs']*100:.1f}%)")
    print(f"  Market-implied    : {sig['p_null']*100:.1f}%  (vig-free Pinnacle avg)")
    print(f"  Edge (skill)      : {sig['effect']*100:+.1f} percentage points")
    print(f"  Binomial p-value  : {sig['p_val']:.4f}  "
          f"({'★ significant' if sig['p_val'] < 0.05 else '— not yet significant'} at α=0.05)")
    print(f"  95% Wilson CI     : [{sig['ci_lo']*100:.1f}%, {sig['ci_hi']*100:.1f}%]")
    print(f"  Bets needed for 80% power (to detect current edge): {sig['n_required']}")
    print()

    # Progress bar toward statistical significance
    pct_done = min(100, sig["n"] / sig["n_required"] * 100)
    bar_len  = 40
    filled   = int(pct_done / 100 * bar_len)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"  Progress to significance: [{bar}] {pct_done:.0f}%")
    print(f"  ({sig['n']}/{sig['n_required']} bets — need {max(0,sig['n_required']-sig['n'])} more)")

    print(f"\n{HR}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def run():
    log.info("=== STRESS TEST: 5-Period Walk-Forward ===")

    hist = load_full_history()
    log.info(f"Loaded {len(hist)} DB soccer matches")

    period_summaries = []
    period_data      = []   # (bt_feats, scored, label) — for re-use in grid/kelly/mc
    all_bets         = []

    for label, cutoff, bt_start, bt_end, seasons in PERIODS:
        log.info(f"\n{'━'*60}")
        log.info(f"Period {label}  [{bt_start} – {bt_end}]  cutoff={cutoff}")

        fduk = fetch_fduk_period(bt_start, bt_end, seasons)
        if fduk.empty:
            log.warning(f"No FDUK data for {label} — skipping"); continue

        train_hist = hist[hist["match_date"].dt.date <= cutoff].copy()
        log.info(f"  Training rows: {len(train_hist)}")

        try:
            model, league_models, bt_feats, ts_m = build_period_model(
                train_hist, fduk, cutoff)
        except Exception as e:
            log.error(f"Model build failed for {label}: {e}"); continue

        scored = prescore(bt_feats, model, league_models)
        period_data.append((bt_feats, scored, label))

        # Default-threshold bets, bankroll carries forward
        bets = simulate(
            bt_feats, scored,
            starting_bk=all_bets[-1]["bankroll"] if all_bets else STARTING_BANKROLL,
            period_label=label,
        )
        all_bets.extend(bets)

        df_b   = pd.DataFrame(bets) if bets else pd.DataFrame()
        staked = df_b["stake_eur"].sum() if not df_b.empty else 0
        pnl    = df_b["pnl"].sum()       if not df_b.empty else 0
        wins   = int(df_b["won"].sum())  if not df_b.empty else 0
        if not df_b.empty:
            bk_arr = np.array([STARTING_BANKROLL] + df_b["bankroll"].tolist())
            peaks  = np.maximum.accumulate(bk_arr)
            max_dd = float(np.max((peaks - bk_arr) / peaks * 100))
        else:
            max_dd = 0.0

        period_summaries.append({
            "period":   label, "matches": len(fduk),
            "bets":     len(bets), "wins":     wins,
            "win_rate": (wins / len(bets) * 100) if bets else 0,
            "staked":   staked, "pnl":     pnl,
            "roi":      (pnl / staked * 100) if staked > 0 else 0,
            "max_dd":   max_dd, "auc":     ts_m["roc_auc"],
        })

    log.info(f"\n{'━'*60}")
    log.info(f"All periods done — {len(all_bets)} total bets")

    # ── Section 2: Threshold grid ─────────────────────────────────────────────
    log.info("Running threshold grid…")
    grid_df = threshold_grid(period_data)

    # ── Section 3: Kelly curve ────────────────────────────────────────────────
    log.info("Running Kelly curve…")
    kelly_res = kelly_curve(period_data)

    # ── Section 4: Monte Carlo ────────────────────────────────────────────────
    log.info(f"Running Monte Carlo (n={len(all_bets)} bets, 10 000 paths)…")
    mc = monte_carlo(all_bets) if all_bets else {}

    # ── Section 5: Significance test ─────────────────────────────────────────
    sig = significance_test(all_bets) if all_bets else {}

    # ── Print ─────────────────────────────────────────────────────────────────
    if mc and sig:
        print_report(period_summaries, grid_df, kelly_res, mc, sig, all_bets)

    # ── Save ──────────────────────────────────────────────────────────────────
    if all_bets:
        out = "/app/data/stress_test_bets.csv"
        pd.DataFrame(all_bets).to_csv(out, index=False)
        grid_df.to_csv("/app/data/stress_test_grid.csv", index=False)
        log.info(f"Saved → {out}")


if __name__ == "__main__":
    run()
