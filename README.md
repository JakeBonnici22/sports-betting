# Sports Betting Model 🎾🏏⚽

An automated, Docker-based **value-betting research system** for **tennis, cricket, and soccer**, running against the **Betfair Exchange**.

It builds calibrated ML probabilities, blends them toward the sharp market price, sizes bets with fractional Kelly, and — most importantly — **measures every bet's Closing Line Value (CLV)** to honestly test whether it has a real edge before any real money is risked.

> **Status: paper trading.** No real money is placed. The system's purpose is to *validate* edge via CLV, not to assume it. It bets only where a model shows demonstrated skill, and it is deliberately conservative. Whether a durable edge exists is treated as an open, measured question — not a claim.

---

## Why CLV is the whole point

Match results are noisy — a good bet can lose and a bad bet can win, so raw P&L tells you almost nothing over hundreds of bets. **Closing Line Value** — how your bet price compares to the final pre-match market price — has ~10× lower variance and reveals a real edge in ~50 bets instead of thousands.

The system captures a genuine **closing-line snapshot** for every match (odds re-fetched within minutes of start) and records CLV on every settled bet. **CLV, not P&L, is the scoreboard.**

---

## Architecture

```
                        Docker Compose
  ┌───────────┐   ┌──────────┐   ┌────────┐   ┌───────────┐   ┌────────┐
  │ scheduler │──▶│  trainer │   │  api   │◀──│ dashboard │   │ mlflow │
  │(APScheduler)│  │ (XGBoost │   │(FastAPI)│  │  (React)  │   │(registry)│
  └─────┬─────┘   │ +LightGBM)│  └───┬────┘   └───────────┘   └────────┘
        │         └────┬─────┘      │
        ▼              ▼            ▼
  ┌───────────────────────────────────────┐        Betfair Exchange API
  │            PostgreSQL 15               │◀──────  (odds, results, paper
  │  matches · odds · predictions · bets   │          & optional live bets)
  └───────────────────────────────────────┘
```

| Service | Port | Role |
|---|---|---|
| `db` | 5432 | PostgreSQL — matches, odds, predictions, bets, CLV history |
| `scheduler` | — | APScheduler pipeline: fetch → train → predict → place → settle → snapshot |
| `api` | 8000 | FastAPI — predictions, P&L, CLV, model stats, paper-trading control |
| `dashboard` | 3001 | React — bets ledger, CLV, model cards, backtests (tooltips throughout) |
| `mlflow` | 5001 | Experiment tracking + model registry with `@champion` promotion |

---

## Sports & markets

The system only bets where a model has **demonstrated skill** (AUC ≥ 0.62) **and** a liquid market exists. Everything else is disabled.

| Market | Status | Notes |
|---|---|---|
| **Tennis — match odds (h2h)** | ✅ live (paper) | Strongest model (AUC ~0.78, calibrated). The core thesis under CLV validation. |
| **Cricket — match odds** | ✅ live (paper) | AUC ~0.71; trained on Cricsheet internationals + franchise (MLC/IPL/BBL/…) + women's. |
| **Soccer — match odds** | ⚠️ per-league, AUC-gated | Only leagues with AUC ≥ 0.62; weak/coin-flip leagues auto-excluded. |
| Tennis set-betting / number-of-sets | ❌ off | Illiquid correct-score markets — CLV uninterpretable and net-losing. |
| Soccer O/U 2.5 & BTTS | ❌ off | Model ≈ coin flip (AUC < 0.58). |
| CS2 (esports) | ❌ off | Decent model, but no liquid exchange market. |

---

## How it works

### Features (`src/models/features.py`)
- **Elo ratings** updated after every match; **surface-specific Elo** for tennis (Hard/Clay/Grass)
- **Rolling form** (last N matches), **head-to-head**, streaks, ranking, cricket toss/venue stats

### Model (`src/models/trainer.py`)
- **XGBoost + LightGBM ensemble**, averaged after calibration
- **Calibration**: Platt (sigmoid) for augmented binary sports, isotonic otherwise — probabilities are meant to be *accurate*, not just ranked
- **Time-ordered train/val/test split** (train on past, test on future — no leakage)
- Registered to **MLflow** each run; the best version by test AUC becomes `@champion`

### Value detection & the Benter market-anchor (`src/strategy/value_engine.py`)
The sharp market carries information the model lacks, so the model probability is **blended toward the vig-removed market price** before sizing — the market is used as a *feature*, not just a benchmark:

```
p_final = (1 − w)·p_model + w·p_market        # w = MARKET_BLEND_WEIGHT (0.40)
edge    = p_final − p_market_vig_removed
```
A guard leaves implausibly large disagreements unblended so the max-edge cap can reject them (likely model error, not edge). Only bets with `MIN_VALUE_EDGE ≤ edge ≤ MAX_VALUE_EDGE` qualify.

### Staking & risk (fractional Kelly)
```
f* = KELLY_FRACTION × (b·p − q) / b
```
- **Quarter-Kelly** (`0.25`) — ~75% of the growth at ~50% of the variance
- Hard cap **3%** / floor **0.5%** of bankroll per bet
- **Daily-exposure cap** and **max-open-bets** limits; drawdown circuit-breaker

### Fees modelled
- Betfair **commission 5%** in the per-bet EV
- Betfair **Expert Fee** (up to 40% of profit) surfaced in ROI reporting, so profitability projections are realistic

---

## Daily pipeline (automated, UTC)

| Time | Job |
|---|---|
| 05:00 | Morning pipeline — fetch odds/results, retrain models, predict |
| 06:15 | Auto-place paper bets (morning) |
| 11:00 | Midday refresh + predict + place |
| 17:00 | Evening refresh + predict |
| 17:30 | Auto-place paper bets (evening) |
| every **20 min** | Settle completed bets (via Betfair market result); handles voids/walkovers |
| every **15 min** | **Closing-line snapshot** — re-fetch odds for matches starting within ~1h (for true CLV) |
| every 6h | Betfair session keep-alive |

---

## Quick start

**Prerequisites:** Docker + Docker Compose, a Betfair account (app key + certs) for exchange odds, and free API keys below.

```bash
cp .env.example .env      # fill in POSTGRES_PASSWORD, Betfair creds, ODDS_API_KEY, etc.
docker compose up -d
```
On first launch the DB initialises, the scheduler detects no models and runs the full pipeline, and models train once enough history is fetched.

- Dashboard → `http://localhost:3001`
- API docs → `http://localhost:8000/docs`
- MLflow → `http://localhost:5001`

**Free data keys:** [The Odds API](https://the-odds-api.com) (odds), [Football-Data.org](https://www.football-data.org) (soccer). Tennis history: [Jeff Sackmann datasets](https://github.com/JeffSackmann/tennis_atp); cricket: [Cricsheet](https://cricsheet.org) — no key needed.

---

## API reference (selected)

| Endpoint | Method | Description |
|---|---|---|
| `/predictions` | GET | Current value bets (filter by sport, market, days) |
| `/bets/today` | GET | Today's HIGH/MEDIUM/LOW bets |
| `/stats/pnl` · `/stats/pnl/by-market` | GET | P&L, ROI (incl. net-of-Expert-Fee), by sport/market |
| `/stats/clv` | GET | **Closing Line Value** — the edge-validation metric |
| `/stats/model` | GET | AUC, accuracy, calibration, training history |
| `/paper/bankroll` · `/paper/bets` · `/paper/log` | GET | Paper-trading state, ledger, activity |
| `/paper/run-placement` · `/paper/run-settlement` | POST | Trigger a placement / settlement cycle |
| `/backtest/summary` | GET | Walk-forward backtest results |
| `/health` | GET | Health check |

Paper bets are **placed and settled automatically** by the scheduler — the `/paper/*` POST endpoints just let you trigger a cycle manually. `/live/*` and `/trading/*` control optional Betfair exchange execution (off by default).

---

## Configuration

Key knobs in `src/strategy/value_engine.py` (many are env-overridable):

```python
MIN_VALUE_EDGE      = 0.03    # min edge to bet (3%)
MAX_VALUE_EDGE      = 0.15    # reject implausibly large edges (likely model error)
KELLY_FRACTION      = 0.25    # quarter-Kelly
MAX_STAKE_PCT       = 0.03    # 3% bankroll cap per bet
MARKET_BLEND_WEIGHT = 0.40    # Benter anchor: trust the market 40% (env: MARKET_BLEND_WEIGHT)
MIN_BET_AUC         = 0.62    # skip markets/leagues below this skill floor (env: MIN_BET_AUC)
BETFAIR_COMMISSION  = 0.05
BETFAIR_EXPERT_FEE  = 0.40    # profit tax on consistent winners (env: BETFAIR_EXPERT_FEE)
```

---

## Project structure

```
sports-betting/
├── docker-compose.yml · Dockerfile.{trainer,scheduler,api,dashboard}
├── requirements.txt · .env.example
├── scripts/                 # backtests, init.sql, one-off data loaders, monitoring
├── src/
│   ├── data/fetcher.py      # Betfair + Odds API + historical data (odds, results, snapshots)
│   ├── models/
│   │   ├── features.py      # Elo, form, H2H, surface/toss features
│   │   └── trainer.py       # XGBoost+LightGBM, calibration, MLflow registry/champions
│   ├── strategy/value_engine.py  # value detection, market-anchor blend, Kelly staking
│   ├── execution/           # paper_trader, betfair_client, live_trader, alerts
│   ├── trading/             # exchange order/position management (optional live)
│   ├── analysis/            # backtests, walk-forward, stress tests
│   ├── api/main.py          # FastAPI endpoints
│   └── scheduler.py         # APScheduler pipeline
├── dashboard/               # React + Vite + Tailwind dashboard
└── tests/                   # unit tests (pytest)
```

*(The runtime `data/` directory — trained `.pkl` models and the MLflow store — is git-ignored, not source code.)*

---

## Disclaimer

Paper-trading research software provided as-is. **No edge is claimed or guaranteed** — validating whether one exists is the entire point, and it's an open question. Sports betting is high-variance and can lose money. Only bet within your means and where it is legal in your jurisdiction.
