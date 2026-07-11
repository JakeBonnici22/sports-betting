"""
Filter parameter sweep — find the config that maximises bet count while keeping ROI > 0.
Trains once on data up to Apr 15, 2026 then re-runs simulate() with different thresholds.

Usage:
    docker compose exec api python /app/scripts/sweep_filters.py
"""
import sys, os
sys.path.insert(0, "/app")

import logging
logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

import src.analysis.backtest_6m as bt
from datetime import date

# ── Training window (zero leakage) ────────────────────────────────────────────
bt.TRAINING_CUTOFF = date(2026, 4, 15)
bt.BACKTEST_START  = date(2026, 4, 16)
bt.BACKTEST_END    = date(2026, 5, 16)

print("=== FILTER SWEEP ===")
print(f"Backtest: {bt.BACKTEST_START} – {bt.BACKTEST_END}  |  Cutoff: {bt.TRAINING_CUTOFF}\n")

# ── Load & train once ─────────────────────────────────────────────────────────
print("Loading FDUK data...", flush=True)
fduk = bt.fetch_fduk_window()
hist = bt.load_full_history()
train_hist = hist[hist["match_date"].dt.date <= bt.TRAINING_CUTOFF].copy()

print(f"FDUK: {len(fduk)} matches | Train history: {len(train_hist)} rows")
print("Training models (this takes ~30s)...", flush=True)

model, ou_model, btts_model, bt_feats, feat_cols, metrics, league_models = \
    bt.build_and_train(train_hist, fduk)

# Tennis
print("Training tennis model...", flush=True)
td_all  = bt.fetch_tennis_all_years(list(range(2019, 2027)))
hist_db = bt.load_tennis_db_history()
tennis_model, tennis_bt_feats = bt.build_and_train_tennis(hist_db, td_all)

# CS2
print("Training CS2 model...", flush=True)
cs2_hist = bt.load_cs2_db_history()
cs2_model, cs2_bt_feats = bt.build_and_train_cs2(cs2_hist)

print("Models ready.\n")


def run_config(label, min_prob, min_odds, max_edge, min_prob_ou, max_edge_ou):
    """Patch module globals, run all simulators, return summary dict."""
    bt.MIN_PROB        = min_prob
    bt.MIN_ODDS        = min_odds
    bt.MIN_ODDS_TENNIS = max(1.20, min_odds - 0.20)
    bt.MAX_VALUE_EDGE  = max_edge
    bt.MIN_PROB_OU     = min_prob_ou
    bt.MAX_EDGE_OU     = max_edge_ou
    # keep MIN_VALUE_EDGE and MIN_EDGE_OU fixed
    bt.MIN_VALUE_EDGE  = 0.03
    bt.MIN_EDGE_OU     = 0.03
    bt.MAX_ODDS        = 6.0

    h2h   = bt.simulate(bt_feats, model, league_models)
    ou    = bt.simulate_ou(bt_feats, ou_model, h2h)
    btts  = bt.simulate_btts(btts_model, h2h + ou)
    tenn  = bt.simulate_tennis(tennis_bt_feats, tennis_model, h2h + ou) if tennis_model else []
    cs2   = bt.simulate_cs2(cs2_bt_feats, cs2_model, h2h + ou + btts + tenn) if cs2_model else []

    all_bets = h2h + ou + btts + tenn + cs2
    if not all_bets:
        return dict(label=label, n=0, roi=0, win_rate=0,
                    h2h=0, ou=0, btts=0, tennis=0, cs2=0,
                    min_prob=min_prob, min_odds=min_odds, max_edge=max_edge,
                    min_prob_ou=min_prob_ou, max_edge_ou=max_edge_ou)

    import pandas as pd
    df = pd.DataFrame(all_bets)
    total_stake  = df["stake_eur"].sum()
    total_pnl    = df["pnl"].sum()
    roi          = total_pnl / total_stake * 100 if total_stake > 0 else 0
    win_rate     = df["won"].mean() * 100

    return dict(
        label=label, n=len(df), roi=round(roi, 1), win_rate=round(win_rate, 1),
        h2h=len(h2h), ou=len(ou), btts=len(btts), tennis=len(tenn), cs2=len(cs2),
        min_prob=min_prob, min_odds=min_odds, max_edge=max_edge,
        min_prob_ou=min_prob_ou, max_edge_ou=max_edge_ou,
        pnl=round(total_pnl, 2), final_bankroll=round(df["bankroll"].iloc[-1], 2),
    )


# ── Config grid ───────────────────────────────────────────────────────────────
# Format: (label, min_prob, min_odds, max_edge, min_prob_ou, max_edge_ou)
configs = [
    ("A  baseline",      0.60, 1.50, 0.10, 0.60, 0.08),
    ("B  +max_edge",     0.60, 1.50, 0.15, 0.60, 0.12),
    ("C  +max_edge++",   0.60, 1.50, 0.20, 0.60, 0.15),
    ("D  -min_prob",     0.57, 1.50, 0.15, 0.57, 0.12),
    ("E  -min_odds",     0.60, 1.30, 0.15, 0.60, 0.12),
    ("F  all relaxed",   0.55, 1.30, 0.20, 0.55, 0.15),
    ("G  moderate",      0.57, 1.40, 0.15, 0.57, 0.12),
    ("H  no_max_edge",   0.58, 1.40, 0.30, 0.58, 0.20),
    ("I  deep_relax",    0.55, 1.30, 0.25, 0.55, 0.20),
]

results = []
for cfg in configs:
    label, min_prob, min_odds, max_edge, min_prob_ou, max_edge_ou = cfg
    print(f"  Running {label}...", flush=True)
    r = run_config(label, min_prob, min_odds, max_edge, min_prob_ou, max_edge_ou)
    results.append(r)

# ── Print results table ───────────────────────────────────────────────────────
print("\n" + "="*105)
print(f"{'Config':<18} {'Bets':>5} {'ROI%':>7} {'Win%':>6} {'PnL':>7} {'BankRoll':>9} "
      f"{'H2H':>5} {'O/U':>5} {'BTTS':>5} {'Tenn':>5} {'CS2':>5} "
      f"{'minP':>5} {'minO':>5} {'maxE':>5} {'maxOUE':>7}")
print("-"*105)
for r in results:
    print(f"{r['label']:<18} {r['n']:>5} {r['roi']:>7.1f} {r['win_rate']:>6.1f} "
          f"{r.get('pnl', 0):>7.2f} {r.get('final_bankroll', 100):>9.2f} "
          f"{r['h2h']:>5} {r['ou']:>5} {r['btts']:>5} {r['tennis']:>5} {r['cs2']:>5} "
          f"{r['min_prob']:>5.2f} {r['min_odds']:>5.2f} {r['max_edge']:>5.2f} {r['max_edge_ou']:>7.2f}")
print("="*105)

# ── Recommendation ────────────────────────────────────────────────────────────
positive = [r for r in results if r["roi"] > 0 and r["n"] >= 50]
if positive:
    best = max(positive, key=lambda r: r["n"])
    print(f"\nBEST CONFIG (most bets with ROI > 0%): [{best['label'].strip()}]")
    print(f"  Bets: {best['n']}  |  ROI: {best['roi']}%  |  PnL: {best.get('pnl',0):.2f}")
    print(f"  MIN_PROB={best['min_prob']}  MIN_ODDS={best['min_odds']}  "
          f"MAX_VALUE_EDGE={best['max_edge']}  MIN_PROB_OU={best['min_prob_ou']}  MAX_EDGE_OU={best['max_edge_ou']}")
else:
    best_n = max(results, key=lambda r: r["n"])
    best_roi = max(results, key=lambda r: r["roi"])
    print(f"\nNo config hit ROI>0% with 50+ bets.")
    print(f"  Most bets: [{best_n['label'].strip()}] — {best_n['n']} bets, ROI {best_n['roi']}%")
    print(f"  Best ROI:  [{best_roi['label'].strip()}] — {best_roi['n']} bets, ROI {best_roi['roi']}%")
