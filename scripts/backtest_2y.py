"""
2-year walk-forward backtest: Apr 5, 2024 – Apr 4, 2026
Model trained on data up to Apr 4, 2024 only (zero leakage).

Doubles the backtest window vs the 1-year script to reach statistical
significance on Soccer H2H (need ~144 bets; 1y gives ~55).

O/U thresholds are lowered for exploration only (not changing live filters):
  MIN_EDGE_OU  0.04 → 0.015   (more bets, same direction)
  MIN_PROB_OU  0.60 → 0.52

Usage:
    docker compose run --rm api python /app/scripts/backtest_2y.py
"""
import sys, os
sys.path.insert(0, "/app")

import src.analysis.backtest_6m as bt
from datetime import date

# ── 2-year window ─────────────────────────────────────────────────────────────
bt.TRAINING_CUTOFF = date(2024, 4, 4)
bt.BACKTEST_START  = date(2024, 4, 5)
bt.BACKTEST_END    = date(2026, 4, 4)

# ── Lower O/U thresholds for exploration (live stays at 0.04 / 0.60) ─────────
bt.MIN_EDGE_OU  = 0.015
bt.MIN_PROB_OU  = 0.52

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

import math
import pandas as pd
from pathlib import Path


def _sig_stats(bets_sub):
    """Return (n, wr, p0, roi, z, p_val, n_need) for a subset of bets."""
    df = pd.DataFrame(bets_sub)
    n = len(df)
    if n == 0:
        return 0, 0, 0, 0, 0, 1.0, 9999
    wins    = int(df["won"].sum())
    wr      = wins / n
    staked  = df["stake_eur"].sum()
    roi     = (df["pnl"].sum() / staked * 100) if staked > 0 else 0.0
    avg_odds = df["odds"].mean()
    p0      = 1.0 / avg_odds if avg_odds > 0 else 0.5
    se      = math.sqrt(max(p0 * (1 - p0) / n, 1e-12))
    z       = (wr - p0) / se
    p_val   = math.erfc(z / math.sqrt(2)) / 2
    effect  = wr - p0
    if effect > 1e-4:
        n_need = int(math.ceil(((1.645 + 0.842) / (effect / math.sqrt(p0 * (1 - p0)))) ** 2))
    else:
        n_need = 9999
    return n, wr, p0, roi, z, p_val, n_need


def print_production_recommendation(all_bets):
    """Print a clear production recommendation based on significance results."""
    df = pd.DataFrame(all_bets)
    if df.empty or "market" not in df.columns:
        return

    markets = {
        "Soccer H2H":  ("h2h",        False),
        "Soccer O/U":  ("ou25",       False),
        "Tennis H2H":  ("tennis_h2h", False),   # training data debiased
        "CS2 H2H":     ("cs2_h2h",    False),
    }

    results = {}
    for label, (mkt, biased) in markets.items():
        sub = df[df["market"] == mkt].to_dict("records")
        n, wr, p0, roi, z, p_val, n_need = _sig_stats(sub)
        results[label] = {"n": n, "wr": wr, "p0": p0, "roi": roi,
                          "z": z, "p": p_val, "n_need": n_need, "biased": biased}

    W = 68
    print(f"\n{'=' * W}")
    print("  PRODUCTION RECOMMENDATION")
    print(f"{'=' * W}")

    approved, watch, reject = [], [], []
    for label, r in results.items():
        if r["n"] == 0:
            continue
        if r["biased"]:
            watch.append((label, r, "biased data"))
        elif r["p"] < 0.05:
            approved.append((label, r))
        elif r["p"] < 0.20:
            watch.append((label, r, f"need {max(0, r['n_need'] - r['n'])} more bets"))
        else:
            reject.append((label, r))

    if approved:
        print("\n  APPROVED for production (p<0.05, unbiased):")
        for label, r in approved:
            print(f"    ✓ {label:<14} n={r['n']:4d}  p={r['p']:.3f}  ROI={r['roi']:+.1f}%  "
                  f"WR={r['wr']*100:.1f}%")
        print("    → Bet at FULL Kelly fraction (current 0.25x)")

    if watch:
        print("\n  WATCH — bet at reduced Kelly (0.25x) while accumulating data:")
        for label, r, reason in watch:
            print(f"    ~ {label:<14} n={r['n']:4d}  p={r['p']:.3f}  ROI={r['roi']:+.1f}%  "
                  f"({reason})")

    if reject:
        print("\n  INSUFFICIENT EVIDENCE — paper trade only:")
        for label, r in reject:
            print(f"    ✗ {label:<14} n={r['n']:4d}  p={r['p']:.3f}  ROI={r['roi']:+.1f}%")

    cs2_n = len(df[df["market"] == "cs2_h2h"])
    print(f"\n  CS2: {cs2_n} backtest bets — accumulate live until n≥50, then re-evaluate")
    print(f"\n{'=' * W}\n")


def run_2y():
    log.info(f"=== 2-Year Backtest: {bt.BACKTEST_START} – {bt.BACKTEST_END} ===")
    log.info(f"Training cutoff: {bt.TRAINING_CUTOFF}")
    log.info(f"O/U thresholds: MIN_EDGE={bt.MIN_EDGE_OU}  MIN_PROB={bt.MIN_PROB_OU}")

    # ── Soccer ────────────────────────────────────────────────────────────────
    fduk = bt.fetch_fduk_window()
    if fduk.empty:
        log.error("No FDUK data — aborting"); return []

    hist = bt.load_full_history()
    train_hist = hist[hist["match_date"].dt.date <= bt.TRAINING_CUTOFF].copy()
    log.info(f"Soccer training history: {len(train_hist)} matches (up to {bt.TRAINING_CUTOFF})")

    model, ou_model, btts_model, bt_feats, feat_cols, metrics, league_models = \
        bt.build_and_train(train_hist, fduk)

    h2h_bets  = bt.simulate(bt_feats, model, league_models)
    ou_bets   = bt.simulate_ou(bt_feats, ou_model, h2h_bets)
    btts_bets = bt.simulate_btts(btts_model, h2h_bets + ou_bets)

    # ── Tennis ────────────────────────────────────────────────────────────────
    log.info("Fetching tennis data…")
    td_all = bt.fetch_tennis_all_years(list(range(2019, 2027)))
    hist_db = bt.load_tennis_db_history()
    tennis_model, tennis_bt_feats = bt.build_and_train_tennis(hist_db, td_all)
    tennis_bets = bt.simulate_tennis(tennis_bt_feats, tennis_model,
                                     h2h_bets + ou_bets) if tennis_model else []

    # ── CS2 ───────────────────────────────────────────────────────────────────
    log.info("Building CS2 model…")
    cs2_hist = bt.load_cs2_db_history()
    cs2_model, cs2_bt_feats = bt.build_and_train_cs2(cs2_hist)
    prior_all = h2h_bets + ou_bets + btts_bets + tennis_bets
    cs2_bets  = bt.simulate_cs2(cs2_bt_feats, cs2_model, prior_all) if cs2_model else []

    # ── Combine in date order ─────────────────────────────────────────────────
    all_bets = sorted(h2h_bets + ou_bets + btts_bets + tennis_bets + cs2_bets,
                      key=lambda b: (b["date"] or date.min, b["market"]))

    bankroll = bt.STARTING_BANKROLL
    for b in all_bets:
        b["bankroll"] = round(bankroll + b["pnl"], 2)
        bankroll = b["bankroll"]

    log.info(f"Total: {len(h2h_bets)} soccer H2H + {len(ou_bets)} O/U "
             f"+ {len(btts_bets)} BTTS + {len(tennis_bets)} tennis + {len(cs2_bets)} CS2 "
             f"= {len(all_bets)} bets")

    bt.print_report(all_bets, metrics)
    print_production_recommendation(all_bets)

    if all_bets:
        out = Path("/app/data/backtest_2y.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_bets).to_csv(out, index=False)
        log.info(f"Saved to {out}")

    return all_bets


if __name__ == "__main__":
    from datetime import date
    run_2y()
