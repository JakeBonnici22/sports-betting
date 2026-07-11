# Sports Betting Model 🎾⚽

A production-grade, Docker-based sports betting model for **Tennis** and **Soccer**.  
Uses machine learning (XGBoost + isotonic calibration), value betting edge detection,  
and fractional Kelly Criterion staking — all fully automated with daily retraining.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Docker Compose                       │
│                                                         │
│  ┌─────────┐   ┌───────────┐   ┌──────┐   ┌─────────┐ │
│  │scheduler│──▶│  trainer  │   │ api  │◀──│dashboard│ │
│  │(APSched)│   │(XGBoost)  │   │(Fast)│   │(React)  │ │
│  └────┬────┘   └─────┬─────┘   └──┬───┘   └─────────┘ │
│       │              │            │                     │
│       ▼              ▼            ▼                     │
│  ┌─────────────────────────────────────┐               │
│  │          PostgreSQL 15              │               │
│  │  matches · odds · predictions · bets│               │
│  └─────────────────────────────────────┘               │
└─────────────────────────────────────────────────────────┘
```

### Services
| Service | Port | Description |
|---|---|---|
| `db` | 5432 | PostgreSQL — all match, odds, prediction, bet data |
| `scheduler` | — | Daily pipeline: fetch → train → predict |
| `api` | 8000 | FastAPI REST — predictions, P&L, model stats |
| `dashboard` | 3000 | React dashboard — charts, bets, performance |

---

## Quick Start

### 1. Prerequisites
- Docker + Docker Compose installed
- Free API keys (see below)

### 2. Get API Keys (both free)

**The Odds API** — for live odds data  
→ https://the-odds-api.com (free tier: 500 req/month)

**Football-Data.org** — for soccer historical stats  
→ https://www.football-data.org (free tier)

Tennis historical data is pulled from the open-source  
[Jeff Sackmann ATP dataset](https://github.com/JeffSackmann/tennis_atp) — no key needed.

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in your API keys
vim .env
```

### 4. Launch

```bash
docker-compose up -d
```

That's it. On first launch:
- Database is initialised automatically
- The scheduler detects no models exist and runs the full pipeline immediately
- Models train as soon as enough historical data is collected

### 5. Access the dashboard

```
http://localhost:3000
```

API docs at `http://localhost:8000/docs`

---

## Daily Pipeline (Automated)

```
05:00 UTC  →  Fetch latest odds + match data from APIs
05:30 UTC  →  Retrain XGBoost models on latest data
06:00 UTC  →  Value detection + Kelly stake sizing
17:00 UTC  →  Evening odds refresh + reprediction
Every 2h   →  Auto-settle completed bets
```

---

## How the Models Work

### Feature Engineering
- **Elo ratings** — dynamic per-player/team ratings updated after every match
- **Surface-specific Elo** (tennis) — separate ratings for Hard/Clay/Grass
- **Rolling form** — last N matches: win rate, goals/sets, goal difference
- **Head-to-head** — historical H2H win rates
- **Market signals** — vig-removed implied probabilities from sharp bookmakers

### Model
- **XGBoost** with early stopping + regularisation
- **Isotonic calibration** (`CalibratedClassifierCV`) to ensure probabilities are accurate
- **Time-series train/test split** — always trains on past, tests on future (no leakage)
- Soccer: 3-class (home/draw/away); Tennis: binary (p1 wins)

### Value Detection
```
edge = model_probability − vig_removed_market_probability
```
Only bets where **edge ≥ 4%** are recommended.

### Kelly Staking
```
f* = fraction × (b×p − q) / b
```
- Full Kelly × **0.25** (fractional Kelly — significantly reduces variance)
- Hard cap at **3% of bankroll** per bet
- Floor at **0.5%** per bet (only bet if it's worth it)

---

## Bet Tracking

The system uses **paper trading by default** — no real money is placed automatically.

- Predictions appear in the dashboard
- You manually place bets at the recommended bookmaker
- Use the API to log your bets: `POST /bets/place`
- Results auto-settle when match data updates: `POST /bets/settle`

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/predictions` | GET | All value bets (filterable by sport, confidence, days) |
| `/bets/today` | GET | Today's HIGH/MEDIUM confidence bets |
| `/bets/place` | POST | Log a bet (paper trade) |
| `/bets/settle` | POST | Settle a bet result |
| `/stats/pnl` | GET | P&L stats, daily chart data, by sport/confidence |
| `/stats/model` | GET | Model accuracy, AUC, calibration history |
| `/health` | GET | Health check |

Full interactive docs: `http://localhost:8000/docs`

---

## Expected Performance

These are realistic expectations, not guarantees:

- **Edge threshold**: 4–12% expected value edge per bet
- **Bet frequency**: 2–8 value bets per day (markets dependent)
- **Recommended bankroll management**: flat 1–2% stakes, never chase losses
- **Break-even win rate** at 2.0 odds: 50% — model targets 54–58%

> ⚠️ No model guarantees profit. Past performance does not predict future results.  
> Always bet within your means and in jurisdictions where it is legal.

---

## Monitoring

```bash
# Watch scheduler logs
docker-compose logs -f scheduler

# Watch all logs
docker-compose logs -f

# Manual pipeline run
docker-compose exec scheduler python -m src.data.fetcher
docker-compose exec scheduler python -m src.models.trainer
docker-compose exec scheduler python -m src.strategy.value_engine
```

---

## Customisation

### Adjust staking aggression
Edit `src/strategy/value_engine.py`:
```python
KELLY_FRACTION = 0.25   # Lower = safer, higher = more aggressive
MAX_STAKE_PCT = 0.03    # Max 3% of bankroll per bet
MIN_VALUE_EDGE = 0.04   # Min 4% edge to recommend a bet
```

### Add more sports
1. Add sport key to `SPORTS_CONFIG` in `fetcher.py`
2. Implement feature engineering in `features.py`
3. Add training function in `trainer.py`
4. Add value analysis in `value_engine.py`

---

## File Structure

```
sports-betting/
├── docker-compose.yml
├── Dockerfile.{trainer,scheduler,api,dashboard}
├── requirements.txt
├── .env.example
├── scripts/
│   └── init.sql              # Database schema
├── src/
│   ├── data/
│   │   └── fetcher.py        # Odds API + historical data fetching
│   ├── models/
│   │   ├── features.py       # Elo, rolling stats, H2H feature engineering
│   │   └── trainer.py        # XGBoost training + calibration + evaluation
│   ├── strategy/
│   │   └── value_engine.py   # Value detection + Kelly staking
│   ├── api/
│   │   └── main.py           # FastAPI REST endpoints
│   └── scheduler.py          # APScheduler daily pipeline
├── dashboard/
│   ├── src/
│   │   ├── App.jsx           # Main React dashboard
│   │   └── main.jsx
│   ├── package.json
│   └── nginx.conf
└── data/
    └── models/               # Persisted .pkl model files
```
