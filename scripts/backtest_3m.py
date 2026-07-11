"""
3-month walk-forward backtest: Jan 4, 2026 – Apr 3, 2026
Model trained on data up to Jan 3, 2026 only (zero leakage).

Usage:
    docker compose run --rm api python /app/scripts/backtest_3m.py
"""
import sys, os
sys.path.insert(0, "/app")

# Override the window constants before importing backtest_6m
import src.analysis.backtest_6m as bt
from datetime import date

bt.TRAINING_CUTOFF = date(2026, 1, 3)
bt.BACKTEST_START  = date(2026, 1, 4)
bt.BACKTEST_END    = date(2026, 4, 3)

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from pathlib import Path


def run_3m():
    import logging as _log
    log = _log.getLogger(__name__)
    log.info(f"=== 3-Month Backtest: {bt.BACKTEST_START} – {bt.BACKTEST_END} ===")
    log.info(f"Training cutoff: {bt.TRAINING_CUTOFF}")

    # ── Soccer ────────────────────────────────────────────────────────────────
    fduk = bt.fetch_fduk_window()
    if fduk.empty:
        log.error("No FDUK data — aborting"); return []

    hist = bt.load_full_history()
    train_hist = hist[hist["match_date"].dt.date <= bt.TRAINING_CUTOFF].copy()
    log.info(f"Soccer training history: {len(train_hist)} matches (up to {bt.TRAINING_CUTOFF})")

    model, ou_model, btts_model, bt_feats, feat_cols, metrics, league_models = bt.build_and_train(train_hist, fduk)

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

    # Recompute running bankroll in date order
    bankroll = bt.STARTING_BANKROLL
    for b in all_bets:
        b["bankroll"] = round(bankroll + b["pnl"], 2)
        bankroll = b["bankroll"]

    log.info(f"Total: {len(h2h_bets)} soccer H2H + {len(ou_bets)} O/U "
             f"+ {len(btts_bets)} BTTS + {len(tennis_bets)} tennis + {len(cs2_bets)} CS2 "
             f"= {len(all_bets)} bets")

    bt.print_report(all_bets, metrics)

    if all_bets:
        import pandas as pd
        out = Path("/app/data/backtest_3m.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_bets).to_csv(out, index=False)
        log.info(f"Saved to {out}")

    return all_bets


if __name__ == "__main__":
    run_3m()
