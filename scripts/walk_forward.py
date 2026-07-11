"""
Rolling walk-forward validation: 2022-H1 through 2025-H2
=========================================================
8 non-overlapping half-year test windows.
Each fold retrains on ALL data prior to that fold's start date — no leakage.

Tests:
  - Per-fold significance (one-sided z-test vs break-even win rate)
  - Fisher's combined p-value across all folds (χ² = -2 Σ ln(p_i), df=2k)
  - Consistency score (% folds with positive ROI)
  - Slippage sensitivity at 0 / 0.5 / 1 / 2% (odds haircut)
  - Tennis: breakdown by surface (Hard / Clay / Grass)
  - Drawdown per fold + overall

Usage:
    docker compose run --rm api python /app/scripts/walk_forward.py [--market soccer|tennis|all]

Output:
    /app/data/walk_forward_results.csv   — all bets across all folds
    /app/data/walk_forward_summary.csv   — per-fold summary stats
"""

import sys
import os
import math
import logging
import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/app")

import src.analysis.backtest_6m as bt
from scripts.backtest_2y import _sig_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

W = 72  # print width

# ── Fold definitions ───────────────────────────────────────────────────────────
# Each fold: (training_cutoff, backtest_start, backtest_end, label)
# Training cutoff = day before backtest start; model sees NO fold data.
FOLDS = [
    (date(2021, 12, 31), date(2022, 1,  1), date(2022, 6, 30), "2022-H1"),
    (date(2022, 6,  30), date(2022, 7,  1), date(2022, 12,31), "2022-H2"),
    (date(2022, 12, 31), date(2023, 1,  1), date(2023, 6, 30), "2023-H1"),
    (date(2023, 6,  30), date(2023, 7,  1), date(2023, 12,31), "2023-H2"),
    (date(2023, 12, 31), date(2024, 1,  1), date(2024, 6, 30), "2024-H1"),
    (date(2024, 6,  30), date(2024, 7,  1), date(2024, 12,31), "2024-H2"),
    (date(2024, 12, 31), date(2025, 1,  1), date(2025, 6, 30), "2025-H1"),
    (date(2025, 6,  30), date(2025, 7,  1), date(2025, 12,31), "2025-H2"),
]

MARKETS = ["h2h", "ou25", "btts", "tennis_h2h", "cs2_h2h"]
SLIPPAGE_PCTS = [0.0, 0.5, 1.0, 2.0]


# ── Statistical helpers ────────────────────────────────────────────────────────

def fisher_combined_p(p_values: list[float]) -> tuple[float, float]:
    """
    Fisher's method to combine independent p-values.
    χ² = -2 Σ ln(p_i), df = 2k
    Returns (chi2, combined_p_value).
    """
    p_vals = [max(p, 1e-15) for p in p_values]  # guard against p=0
    chi2 = -2.0 * sum(math.log(p) for p in p_vals)
    k = len(p_vals)
    # P(χ²(2k) > chi2) — regularised incomplete gamma:
    # p = 1 - gammainc(k, chi2/2) using scipy if available, else normal approx
    try:
        from scipy.stats import chi2 as chi2_dist
        combined_p = float(chi2_dist.sf(chi2, df=2 * k))
    except ImportError:
        # Normal approximation: z = (chi2 - 2k) / sqrt(4k)
        z = (chi2 - 2 * k) / math.sqrt(4 * k)
        combined_p = math.erfc(z / math.sqrt(2)) / 2
    return chi2, combined_p


def apply_slippage(bets: list[dict], slip_pct: float) -> list[dict]:
    """
    Returns a copy of bets with odds reduced by slip_pct%.
    Recalculates won/pnl accordingly.
    """
    if slip_pct == 0.0:
        return bets
    out = []
    for b in bets:
        b2 = dict(b)
        adj_odds = b["odds"] * (1 - slip_pct / 100)
        adj_odds = max(adj_odds, 1.01)
        b2["odds"] = round(adj_odds, 4)
        if b2["won"]:
            b2["pnl"] = round(b2["stake_eur"] * (adj_odds - 1), 2)
        else:
            b2["pnl"] = round(-b2["stake_eur"], 2)
        out.append(b2)
    return out


def max_drawdown_pct(bets: list[dict], starting: float) -> float:
    """Maximum peak-to-trough drawdown as % of peak."""
    if not bets:
        return 0.0
    bk = np.array([starting] + [b["bankroll"] for b in bets])
    peaks = np.maximum.accumulate(bk)
    dd = (peaks - bk) / peaks * 100
    return float(np.max(dd))


# ── Per-fold runner ────────────────────────────────────────────────────────────

def run_fold(cutoff: date, start: date, end: date, label: str,
             td_all_cache: list, hist_db_cache: list, cs2_hist_cache: list,
             market_filter: str) -> list[dict]:
    """
    Run a single walk-forward fold. Returns list of bet dicts with fold label.
    """
    log.info(f"\n{'─'*W}")
    log.info(f"  FOLD {label}  |  train ≤ {cutoff}  |  test {start} – {end}")
    log.info(f"{'─'*W}")

    # Patch module-level constants
    bt.TRAINING_CUTOFF = cutoff
    bt.BACKTEST_START  = start
    bt.BACKTEST_END    = end

    all_bets = []

    # ── Soccer ────────────────────────────────────────────────────────────────
    if market_filter in ("all", "soccer"):
        fduk = bt.fetch_fduk_window()
        if fduk.empty:
            log.warning(f"  [{label}] No FDUK soccer data for this window — skipping soccer")
        else:
            hist = bt.load_full_history()
            train_hist = hist[hist["match_date"].dt.date <= cutoff].copy()
            log.info(f"  [{label}] Soccer train rows: {len(train_hist)}")

            if len(train_hist) < 200:
                log.warning(f"  [{label}] Too few training rows ({len(train_hist)}) — skipping soccer")
            else:
                model, ou_model, btts_model, bt_feats, _, _, league_models = \
                    bt.build_and_train(train_hist, fduk)

                h2h_bets  = bt.simulate(bt_feats, model, league_models)
                ou_bets   = bt.simulate_ou(bt_feats, ou_model, h2h_bets)
                btts_bets = bt.simulate_btts(btts_model, h2h_bets + ou_bets)

                all_bets.extend(h2h_bets + ou_bets + btts_bets)
                log.info(f"  [{label}] Soccer bets: {len(h2h_bets)} H2H + "
                         f"{len(ou_bets)} O/U + {len(btts_bets)} BTTS")

    # ── Tennis ────────────────────────────────────────────────────────────────
    if market_filter in ("all", "tennis"):
        if hist_db_cache is not None and td_all_cache is not None:
            tennis_model, tennis_bt_feats = bt.build_and_train_tennis(hist_db_cache, td_all_cache)
            if tennis_model:
                tennis_bets = bt.simulate_tennis(tennis_bt_feats, tennis_model,
                                                 [b for b in all_bets if b["market"] in ("h2h", "ou25")])
                all_bets.extend(tennis_bets)
                log.info(f"  [{label}] Tennis bets: {len(tennis_bets)}")
            else:
                log.warning(f"  [{label}] Tennis model failed to train")

    # ── CS2 ───────────────────────────────────────────────────────────────────
    if market_filter in ("all", "cs2"):
        if cs2_hist_cache is not None:
            cs2_model, cs2_bt_feats = bt.build_and_train_cs2(cs2_hist_cache)
            if cs2_model:
                prior_all = [b for b in all_bets]
                cs2_bets  = bt.simulate_cs2(cs2_bt_feats, cs2_model, prior_all)
                all_bets.extend(cs2_bets)
                log.info(f"  [{label}] CS2 bets: {len(cs2_bets)}")

    # Sort by date + assign running bankroll within fold
    all_bets = sorted(all_bets, key=lambda b: (b["date"] or date.min, b["market"]))
    bankroll = bt.STARTING_BANKROLL
    for b in all_bets:
        b["bankroll"] = round(bankroll + b["pnl"], 2)
        bankroll = b["bankroll"]
        b["fold"] = label

    log.info(f"  [{label}] Total bets this fold: {len(all_bets)}")
    return all_bets


# ── Reporting ──────────────────────────────────────────────────────────────────

def print_fold_summary(fold_label: str, bets: list[dict]):
    df = pd.DataFrame(bets)
    if df.empty:
        print(f"  {fold_label}: no bets")
        return

    staked = df["stake_eur"].sum()
    pnl    = df["pnl"].sum()
    roi    = pnl / staked * 100 if staked > 0 else 0.0
    wr     = df["won"].mean() * 100
    final  = df["bankroll"].iloc[-1]
    yld    = (final - bt.STARTING_BANKROLL) / bt.STARTING_BANKROLL * 100

    print(f"  {fold_label}  bets={len(df):4d}  WR={wr:.1f}%  "
          f"ROI={roi:+.1f}%  P&L={pnl:+.2f}€  final=€{final:.2f} ({yld:+.1f}%)")


def print_full_report(fold_results: list[tuple], all_bets: list[dict]):
    df_all = pd.DataFrame(all_bets)

    print(f"\n{'=' * W}")
    print("  WALK-FORWARD VALIDATION REPORT")
    print(f"  {FOLDS[0][3]} – {FOLDS[-1][3]}  |  {len(FOLDS)} half-year folds")
    print(f"  Strategy: MIN_PROB={bt.MIN_PROB}  MIN_EDGE={bt.MIN_VALUE_EDGE}  "
          f"MAX_EDGE={bt.MAX_VALUE_EDGE}  Kelly={bt.KELLY_FRACTION}x")
    print(f"{'=' * W}")

    # ── Per-fold table ─────────────────────────────────────────────────────────
    print(f"\n  {'─'*W}")
    print("  PER-FOLD RESULTS")
    print(f"  {'─'*W}")
    print(f"  {'Fold':8s}  {'n':>5}  {'WR%':>6}  {'BEW%':>6}  {'ROI%':>7}  "
          f"{'z':>5}  {'p':>7}  {'MaxDD%':>7}  Status")
    print(f"  {'─'*W}")

    fold_p_values = {"all": [], "tennis_h2h": [], "h2h": [], "ou25": []}
    fold_rows = []

    for label, bets in fold_results:
        df = pd.DataFrame(bets)
        dd = max_drawdown_pct(bets, bt.STARTING_BANKROLL)
        n, wr, p0, roi, z, p_val, n_need = _sig_stats(bets)

        status = "✓ sig" if p_val < 0.05 else ("~ watch" if p_val < 0.20 else "✗ insig")
        print(f"  {label:8s}  {n:5d}  {wr*100:6.1f}  {p0*100:6.1f}  "
              f"{roi:+7.1f}  {z:5.2f}  {p_val:7.4f}  {dd:7.1f}%  {status}")

        fold_p_values["all"].append(p_val)
        fold_rows.append({
            "fold": label, "n": n, "win_rate": round(wr, 4),
            "break_even_wr": round(p0, 4), "roi": round(roi, 2),
            "z": round(z, 3), "p_val": round(p_val, 4),
            "max_dd_pct": round(dd, 2),
        })

        # Collect per-market p-values
        for mkt in ("tennis_h2h", "h2h", "ou25"):
            sub = [b for b in bets if b.get("market") == mkt]
            if sub:
                _, _, _, _, _, mp, _ = _sig_stats(sub)
                fold_p_values[mkt].append(mp)

    # ── Fisher's combined p-values ─────────────────────────────────────────────
    print(f"\n  {'─'*W}")
    print("  FISHER'S COMBINED P-VALUES (across all folds)")
    print(f"  {'─'*W}")

    fisher_labels = [
        ("All markets",  fold_p_values["all"]),
        ("Tennis H2H",   fold_p_values["tennis_h2h"]),
        ("Soccer H2H",   fold_p_values["h2h"]),
        ("Soccer O/U",   fold_p_values["ou25"]),
    ]
    for label, pvals in fisher_labels:
        if len(pvals) < 2:
            print(f"  {label:<14}: insufficient folds ({len(pvals)})")
            continue
        chi2, combined_p = fisher_combined_p(pvals)
        sig = "*** SIGNIFICANT" if combined_p < 0.01 else \
              ("**  significant" if combined_p < 0.05 else \
               ("*   marginal"   if combined_p < 0.10 else "    not significant"))
        print(f"  {label:<14}: k={len(pvals)}  χ²={chi2:.2f}  "
              f"combined_p={combined_p:.4f}  {sig}")

    # ── Consistency ────────────────────────────────────────────────────────────
    print(f"\n  {'─'*W}")
    print("  CONSISTENCY ANALYSIS")
    print(f"  {'─'*W}")

    df_sum = pd.DataFrame(fold_rows)
    pos_roi_folds = int((df_sum["roi"] > 0).sum())
    consistency   = pos_roi_folds / len(fold_rows) * 100
    print(f"  Folds with positive ROI : {pos_roi_folds}/{len(fold_rows)}  "
          f"({consistency:.0f}%)")
    print(f"  Median fold ROI         : {df_sum['roi'].median():+.2f}%")
    print(f"  Worst fold ROI          : {df_sum['roi'].min():+.2f}%")
    print(f"  Best fold ROI           : {df_sum['roi'].max():+.2f}%")
    print(f"  Folds p<0.05            : {int((df_sum['p_val'] < 0.05).sum())}/{len(fold_rows)}")
    print(f"  Max fold drawdown       : {df_sum['max_dd_pct'].max():.1f}%  "
          f"(avg {df_sum['max_dd_pct'].mean():.1f}%)")

    verdict = "CONSISTENT" if consistency >= 62.5 else \
              ("MIXED"     if consistency >= 50  else "INCONSISTENT")
    print(f"\n  → Consistency verdict: {verdict} ({pos_roi_folds}/{len(fold_rows)} folds profitable)")

    # ── Slippage sensitivity ───────────────────────────────────────────────────
    print(f"\n  {'─'*W}")
    print("  SLIPPAGE SENSITIVITY (all folds combined, odds haircut)")
    print(f"  {'─'*W}")
    print(f"  {'Slip%':>6}  {'n':>5}  {'ROI%':>7}  {'P&L':>8}  {'WR%':>6}")

    for slip in SLIPPAGE_PCTS:
        adj_bets = apply_slippage(all_bets, slip)
        if not adj_bets:
            continue
        df_s = pd.DataFrame(adj_bets)
        staked = df_s["stake_eur"].sum()
        pnl    = df_s["pnl"].sum()
        roi    = pnl / staked * 100 if staked > 0 else 0.0
        wr     = df_s["won"].mean() * 100
        print(f"  {slip:6.1f}%  {len(df_s):5d}  {roi:+7.2f}%  "
              f"{pnl:+8.2f}€  {wr:6.1f}%")

    # ── Tennis surface breakdown ───────────────────────────────────────────────
    tennis_df = df_all[df_all.get("market", pd.Series()) == "tennis_h2h"] \
        if "market" in df_all.columns else pd.DataFrame()
    if not tennis_df.empty and "league" in tennis_df.columns:
        print(f"\n  {'─'*W}")
        print("  TENNIS BY SURFACE")
        print(f"  {'─'*W}")
        print(f"  {'Surface':8s}  {'n':>5}  {'WR%':>6}  {'BEW%':>6}  "
              f"{'ROI%':>7}  {'z':>5}  {'p':>7}")
        for surface in ["Hard", "Clay", "Grass", "Carpet"]:
            sub = tennis_df[tennis_df["league"] == surface].to_dict("records")
            if not sub:
                continue
            n, wr, p0, roi, z, p_val, _ = _sig_stats(sub)
            sig = "*" if p_val < 0.05 else ""
            print(f"  {surface:8s}  {n:5d}  {wr*100:6.1f}  {p0*100:6.1f}  "
                  f"{roi:+7.1f}%  {z:5.2f}  {p_val:7.4f} {sig}")

    # ── Overall aggregate ──────────────────────────────────────────────────────
    print(f"\n  {'─'*W}")
    print("  AGGREGATE ACROSS ALL FOLDS")
    print(f"  {'─'*W}")

    if df_all.empty:
        print("  No bets across all folds.")
    else:
        for mkt_label, mkt_key in [
            ("All markets",  None),
            ("Soccer H2H",   "h2h"),
            ("Soccer O/U",   "ou25"),
            ("Soccer BTTS",  "btts"),
            ("Tennis H2H",   "tennis_h2h"),
            ("CS2 H2H",      "cs2_h2h"),
        ]:
            if mkt_key:
                sub = df_all[df_all["market"] == mkt_key].to_dict("records") \
                    if "market" in df_all.columns else []
            else:
                sub = df_all.to_dict("records")
            if not sub:
                continue
            n, wr, p0, roi, z, p_val, n_need = _sig_stats(sub)
            dd = max_drawdown_pct(sub, bt.STARTING_BANKROLL)
            print(f"  {mkt_label:<14}  n={n:5d}  WR={wr*100:.1f}%  BEW={p0*100:.1f}%  "
                  f"ROI={roi:+.2f}%  z={z:.2f}  p={p_val:.4f}  DD={dd:.1f}%"
                  + (f"  need={max(0,n_need-n)}more" if p_val >= 0.05 and n_need < 9999 else ""))

    # ── Calibration ───────────────────────────────────────────────────────────
    if not df_all.empty and "model_prob" in df_all.columns:
        print(f"\n  {'─'*W}")
        print("  CALIBRATION (model predicted prob vs actual win rate, all folds)")
        print(f"  {'─'*W}")
        bins = [0.0, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.00]
        df_all["prob_bin"] = pd.cut(df_all["model_prob"], bins=bins)
        cal = df_all.groupby("prob_bin", observed=True).agg(
            n=("won","count"), win_rate=("won","mean"),
            avg_prob=("model_prob","mean"), pnl=("pnl","sum")
        )
        print(f"  {'Bin':20s}  {'n':>5}  {'Predicted':>9}  {'Actual':>8}  "
              f"{'Diff':>6}  {'P&L':>8}  Flag")
        for pb, row in cal.iterrows():
            if row["n"] == 0:
                continue
            diff = row["win_rate"] - row["avg_prob"]
            flag = "✓" if abs(diff) < 0.08 else "⚠ calibration drift"
            print(f"  {str(pb):20s}  {int(row['n']):5d}  {row['avg_prob']:9.3f}  "
                  f"{row['win_rate']:8.3f}  {diff:+6.3f}  {row['pnl']:+8.2f}€  {flag}")

    print(f"\n{'=' * W}\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Rolling walk-forward backtest")
    parser.add_argument("--market", choices=["all", "soccer", "tennis", "cs2"],
                        default="all", help="Which markets to include (default: all)")
    parser.add_argument("--folds", type=str, default=None,
                        help="Comma-separated fold labels to run, e.g. '2024-H1,2024-H2'")
    args = parser.parse_args()

    folds_to_run = FOLDS
    if args.folds:
        wanted = set(args.folds.split(","))
        folds_to_run = [f for f in FOLDS if f[3] in wanted]
        if not folds_to_run:
            log.error(f"No matching folds for: {args.folds}"); return

    log.info(f"Walk-forward: {len(folds_to_run)} folds  |  market={args.market}")

    # ── Pre-fetch shared data (expensive — do once outside fold loop) ──────────
    td_all_cache   = None
    hist_db_cache  = None
    cs2_hist_cache = None

    if args.market in ("all", "tennis"):
        log.info("Pre-fetching tennis-data.co.uk CSV files (shared across all folds)…")
        td_all_cache  = bt.fetch_tennis_all_years(list(range(2019, 2027)))
        hist_db_cache = bt.load_tennis_db_history()
        log.info(f"  Tennis: {len(td_all_cache)} td matches + "
                 f"{len(hist_db_cache)} DB (Sackmann) matches")

    if args.market in ("all", "cs2"):
        log.info("Pre-fetching CS2 history…")
        cs2_hist_cache = bt.load_cs2_db_history()
        log.info(f"  CS2: {len(cs2_hist_cache)} matches")

    # ── Run each fold ──────────────────────────────────────────────────────────
    fold_results: list[tuple[str, list[dict]]] = []
    all_bets: list[dict] = []

    for cutoff, start, end, label in folds_to_run:
        bets = run_fold(
            cutoff=cutoff, start=start, end=end, label=label,
            td_all_cache=td_all_cache,
            hist_db_cache=hist_db_cache,
            cs2_hist_cache=cs2_hist_cache,
            market_filter=args.market,
        )
        fold_results.append((label, bets))
        all_bets.extend(bets)

    if not all_bets:
        log.error("No bets produced across any fold — check data availability.")
        return

    log.info(f"\nTotal bets across all folds: {len(all_bets)}")

    # ── Print full report ──────────────────────────────────────────────────────
    print_full_report(fold_results, all_bets)

    # ── Save outputs ───────────────────────────────────────────────────────────
    out_dir = Path("/app/data")
    out_dir.mkdir(parents=True, exist_ok=True)

    bets_path = out_dir / "walk_forward_results.csv"
    pd.DataFrame(all_bets).to_csv(bets_path, index=False)
    log.info(f"All bets saved to {bets_path}")

    summary_rows = []
    for label, bets in fold_results:
        df = pd.DataFrame(bets)
        if df.empty:
            continue
        for mkt in [None] + MARKETS:
            sub = df[df["market"] == mkt].to_dict("records") if mkt else bets
            if not sub:
                continue
            n, wr, p0, roi, z, p_val, n_need = _sig_stats(sub)
            summary_rows.append({
                "fold": label, "market": mkt or "all",
                "n": n, "win_rate": round(wr, 4), "break_even_wr": round(p0, 4),
                "roi": round(roi, 2), "z": round(z, 3), "p_val": round(p_val, 4),
                "n_need": n_need, "max_dd_pct": round(max_drawdown_pct(sub, bt.STARTING_BANKROLL), 2),
            })

    summary_path = out_dir / "walk_forward_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    log.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
