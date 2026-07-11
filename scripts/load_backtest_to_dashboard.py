"""
Reset paper trading tables and load backtest CSV into the dashboard DB.

Usage:
    docker compose run --rm api python /app/scripts/load_backtest_to_dashboard.py /app/data/backtest_3m.csv

The script:
  1. Clears bets, paper_trading_log, daily_performance (preserves matches/predictions/model_runs)
  2. Resets the bankroll_config to the backtest starting value
  3. Inserts each backtest bet as a settled bet (won/lost)
"""
import sys, os, csv
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/app")
import psycopg2
import psycopg2.extras

DB_URL = os.getenv("DATABASE_URL", "postgresql://betuser:betpass@db:5432/betting")
BT_STARTING_BANKROLL = 100.0   # backtest starts at €100
PAPER_STARTING_BANKROLL = 1000.0  # paper trader / dashboard uses 1000 units
SCALE = PAPER_STARTING_BANKROLL / BT_STARTING_BANKROLL  # ×10: scales stakes/PnL to match dashboard units


def load(csv_path: str):
    conn = psycopg2.connect(DB_URL)
    conn.cursor_factory = psycopg2.extras.RealDictCursor
    cur = conn.cursor()

    print(f"Loading {csv_path} into dashboard DB…")

    # ── 1. Clear paper trading data ──────────────────────────────────────────
    cur.execute("DELETE FROM paper_trading_log")
    cur.execute("DELETE FROM bets")
    cur.execute("DELETE FROM daily_performance")
    # Reset sequences so IDs start from 1
    cur.execute("ALTER SEQUENCE bets_id_seq RESTART WITH 1")
    print("  Cleared bets, paper_trading_log, daily_performance")

    # ── 2. Reset bankroll_config ─────────────────────────────────────────────
    cur.execute("""
        UPDATE bankroll_config SET starting_bankroll = %s, updated_at = NOW() WHERE id = 1
    """, (PAPER_STARTING_BANKROLL,))
    print(f"  Reset bankroll_config to {PAPER_STARTING_BANKROLL}u (backtest ×{int(SCALE)} scale)")

    # ── 3. Insert backtest bets ──────────────────────────────────────────────
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"  Inserting {len(rows)} bets…")

    for row in rows:
        # Parse date — bets are settled (match already played)
        bet_date_str = row.get("date", "")
        try:
            bet_dt = datetime.strptime(bet_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            bet_dt = datetime.now(timezone.utc)

        won = str(row.get("won", "")).strip().lower() in ("true", "1", "yes")
        status = "won" if won else "lost"
        # Scale from €100 base to 1000-unit base so dashboard numbers are consistent
        pnl   = round(float(row.get("pnl", 0)) * SCALE, 4)
        stake = round(float(row.get("stake_eur", 0)) * SCALE, 4)
        odds  = float(row.get("odds", 1))
        selection = row.get("selection", "")
        sport = "tennis" if "tennis" in str(row.get("market", "")) else "soccer"

        cur.execute("""
            INSERT INTO bets
                (match_id, sport, selection, stake_units, odds, status, pnl,
                 settled_at, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            None,       # match_id — nullable, no FK required
            sport,
            selection,
            stake,
            round(odds, 4),
            status,
            pnl,
            bet_dt,     # settled_at = match date
            bet_dt,     # created_at = match date
        ))

    conn.commit()
    print(f"  Done. {len(rows)} bets inserted.")

    # ── 4. Verify ────────────────────────────────────────────────────────────
    cur.execute("""
        SELECT status, COUNT(*) as n, ROUND(SUM(pnl)::numeric, 2) as total_pnl
        FROM bets GROUP BY status ORDER BY status
    """)
    for r in cur.fetchall():
        print(f"    {r['status']:8s}: {r['n']:3d} bets  pnl={r['total_pnl']}")

    cur.execute("SELECT ROUND(SUM(pnl)::numeric, 2) FROM bets WHERE status IN ('won','lost')")
    net = cur.fetchone()["round"]
    final = round(PAPER_STARTING_BANKROLL + float(net or 0), 2)
    roi = round(float(net or 0) / PAPER_STARTING_BANKROLL * 100, 2)
    print(f"  Net P&L: {net}u  ({roi:+.2f}% ROI)  →  Final bankroll: {final}u")

    cur.close()
    conn.close()


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "/app/data/backtest_3m.csv"
    if not Path(csv_path).exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)
    load(csv_path)
