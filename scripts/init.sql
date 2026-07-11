-- Sports Betting Model Database Schema

CREATE TABLE IF NOT EXISTS matches (
    id SERIAL PRIMARY KEY,
    sport VARCHAR(20) NOT NULL,
    match_id VARCHAR(100) UNIQUE NOT NULL,
    home_team VARCHAR(100),
    away_team VARCHAR(100),
    player1 VARCHAR(100),
    player2 VARCHAR(100),
    league VARCHAR(100),
    match_date TIMESTAMPTZ,
    status VARCHAR(20) DEFAULT 'upcoming',
    home_score INTEGER,
    away_score INTEGER,
    winner VARCHAR(100),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS odds (
    id SERIAL PRIMARY KEY,
    match_id VARCHAR(100) REFERENCES matches(match_id),
    bookmaker VARCHAR(50),
    market VARCHAR(50),
    selection VARCHAR(100),
    odds DECIMAL(10,4),
    recorded_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    match_id VARCHAR(100) REFERENCES matches(match_id),
    sport VARCHAR(20),
    model_version VARCHAR(50),
    selection VARCHAR(100),
    predicted_prob DECIMAL(8,6),
    implied_prob DECIMAL(8,6),
    value_edge DECIMAL(8,6),
    best_odds DECIMAL(10,4),
    bookmaker VARCHAR(50),
    kelly_fraction DECIMAL(8,6),
    recommended_stake_pct DECIMAL(8,6),
    confidence VARCHAR(20),
    market_status VARCHAR(20) DEFAULT 'paper_only',
    market VARCHAR(30) DEFAULT 'h2h',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Backfill for existing DBs
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS market_status VARCHAR(20) DEFAULT 'paper_only';
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS market VARCHAR(30) DEFAULT 'h2h';

CREATE TABLE IF NOT EXISTS bets (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER REFERENCES predictions(id),
    match_id VARCHAR(100) REFERENCES matches(match_id),
    sport VARCHAR(20),
    selection VARCHAR(100),
    stake_units DECIMAL(10,4),
    odds DECIMAL(10,4),
    status VARCHAR(20) DEFAULT 'pending',
    pnl DECIMAL(10,4),
    settled_at TIMESTAMPTZ,
    market VARCHAR(30) DEFAULT 'h2h',
    market_status VARCHAR(20) DEFAULT 'paper_only',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Backfill for existing bets tables
ALTER TABLE bets ADD COLUMN IF NOT EXISTS market VARCHAR(30) DEFAULT 'h2h';
ALTER TABLE bets ADD COLUMN IF NOT EXISTS market_status VARCHAR(20) DEFAULT 'paper_only';

CREATE TABLE IF NOT EXISTS model_runs (
    id SERIAL PRIMARY KEY,
    sport VARCHAR(60),
    model_type VARCHAR(50),
    version VARCHAR(50),
    accuracy DECIMAL(8,6),
    logloss DECIMAL(8,6),
    roc_auc DECIMAL(8,6),
    calibration_score DECIMAL(8,6),
    training_samples INTEGER,
    feature_importance JSONB,
    ran_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS daily_performance (
    id SERIAL PRIMARY KEY,
    date DATE UNIQUE,
    total_bets INTEGER DEFAULT 0,
    won INTEGER DEFAULT 0,
    lost INTEGER DEFAULT 0,
    pending INTEGER DEFAULT 0,
    total_staked DECIMAL(10,4) DEFAULT 0,
    total_pnl DECIMAL(10,4) DEFAULT 0,
    roi DECIMAL(8,4) DEFAULT 0,
    cumulative_pnl DECIMAL(10,4) DEFAULT 0
);

CREATE TABLE IF NOT EXISTS paper_trading_log (
    id SERIAL PRIMARY KEY,
    bet_id INTEGER REFERENCES bets(id),
    action VARCHAR(30) NOT NULL,        -- PLACE, SETTLE_WON, SETTLE_LOST, SKIP
    details JSONB,
    bankroll_before DECIMAL(12,4),
    bankroll_after DECIMAL(12,4),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS bankroll_config (
    id SERIAL PRIMARY KEY,
    starting_bankroll DECIMAL(12,4) DEFAULT 1000.0,
    max_daily_exposure_pct DECIMAL(6,4) DEFAULT 0.10,
    max_open_bets INTEGER DEFAULT 20,
    kelly_fraction DECIMAL(6,4) DEFAULT 0.25,
    min_confidence VARCHAR(10) DEFAULT 'MEDIUM',
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Insert default bankroll config
INSERT INTO bankroll_config (starting_bankroll) VALUES (1000.0)
ON CONFLICT DO NOTHING;

-- Additional match stat columns (backfilled from FDUK CSVs)
ALTER TABLE matches ADD COLUMN IF NOT EXISTS home_shots_on_target INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS away_shots_on_target INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS home_shots INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS away_shots INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS home_corners INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS away_corners INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS home_yellows INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS away_yellows INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS home_reds INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS away_reds INTEGER;

-- Live trading bets (real money on Betfair Exchange)
CREATE TABLE IF NOT EXISTS live_bets (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER REFERENCES predictions(id),
    match_id VARCHAR(100) REFERENCES matches(match_id),
    sport VARCHAR(20),
    selection VARCHAR(100),
    -- Betfair identifiers
    betfair_market_id VARCHAR(30),
    betfair_selection_id BIGINT,
    betfair_bet_id VARCHAR(50),           -- exchange order ID returned by placeOrders
    -- Stake and odds
    requested_stake_gbp DECIMAL(10,2),
    matched_stake_gbp DECIMAL(10,2),      -- actual filled amount
    requested_odds DECIMAL(10,4),
    matched_odds DECIMAL(10,4),           -- actual execution price
    commission_pct DECIMAL(5,4) DEFAULT 0.05,
    -- Settlement
    status VARCHAR(20) DEFAULT 'pending', -- pending / matched / won / lost / cancelled / lapsed
    pnl_gbp DECIMAL(10,4),               -- net of commission
    settled_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    -- Closing Line Value (CLV) tracking
    closing_odds DECIMAL(10,4),          -- market price at match kick-off
    clv DECIMAL(10,6)                    -- (matched_odds - closing_odds) / closing_odds; positive = beat the close
);

CREATE INDEX IF NOT EXISTS idx_live_bets_status ON live_bets(status);
CREATE INDEX IF NOT EXISTS idx_live_bets_match ON live_bets(match_id);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_matches_date ON matches(match_date);
CREATE INDEX IF NOT EXISTS idx_matches_sport ON matches(sport);
CREATE INDEX IF NOT EXISTS idx_predictions_match ON predictions(match_id);
CREATE INDEX IF NOT EXISTS idx_bets_status ON bets(status);
CREATE INDEX IF NOT EXISTS idx_odds_match ON odds(match_id);

-- Cricket extra columns (toss and venue are key features for T20 prediction)
ALTER TABLE matches ADD COLUMN IF NOT EXISTS toss_winner  VARCHAR(100);
ALTER TABLE matches ADD COLUMN IF NOT EXISTS toss_decision VARCHAR(10);   -- 'bat' or 'field'
ALTER TABLE matches ADD COLUMN IF NOT EXISTS venue         VARCHAR(200);

-- Tennis rank and set columns for model features
ALTER TABLE matches ADD COLUMN IF NOT EXISTS p1_rank      FLOAT;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS p2_rank      FLOAT;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS p1_sets_won  INTEGER;
ALTER TABLE matches ADD COLUMN IF NOT EXISTS p2_sets_won  INTEGER;

-- CS2 map-level results (granular map betting)
CREATE TABLE IF NOT EXISTS cs2_maps (
    id          SERIAL PRIMARY KEY,
    match_id    VARCHAR(100) REFERENCES matches(match_id) ON DELETE CASCADE,
    map_number  INTEGER NOT NULL,
    map_name    VARCHAR(50),
    team1       VARCHAR(100),
    team2       VARCHAR(100),
    team1_score INTEGER,
    team2_score INTEGER,
    winner      VARCHAR(100),
    match_date  TIMESTAMPTZ,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_cs2_maps_unique  ON cs2_maps(match_id, map_number);
CREATE INDEX        IF NOT EXISTS idx_cs2_maps_match   ON cs2_maps(match_id);
CREATE INDEX        IF NOT EXISTS idx_cs2_maps_name    ON cs2_maps(map_name);
CREATE INDEX        IF NOT EXISTS idx_cs2_maps_date    ON cs2_maps(match_date);

-- ── Exchange Trading ──────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS trading_sessions (
    id           SERIAL PRIMARY KEY,
    session_id   VARCHAR(20) UNIQUE NOT NULL,
    started_at   TIMESTAMPTZ DEFAULT NOW(),
    ended_at     TIMESTAMPTZ,
    total_trades INTEGER DEFAULT 0,
    total_pnl_gbp DECIMAL(10,4) DEFAULT 0,
    status       VARCHAR(20) DEFAULT 'running'   -- running | completed | error
);

CREATE TABLE IF NOT EXISTS trades (
    id               SERIAL PRIMARY KEY,
    session_id       VARCHAR(20),
    market_id        VARCHAR(30) NOT NULL,
    selection_id     BIGINT NOT NULL,
    selection_name   VARCHAR(150),
    sport            VARCHAR(20),
    -- Entry leg
    entry_side       VARCHAR(4) NOT NULL,         -- BACK or LAY
    entry_price      DECIMAL(10,4),
    entry_stake_gbp  DECIMAL(10,2),
    entry_bet_id     VARCHAR(50),
    -- Exit leg (green-up / stop-loss)
    exit_side        VARCHAR(4),
    exit_price       DECIMAL(10,4),
    exit_stake_gbp   DECIMAL(10,2),
    exit_bet_id      VARCHAR(50),
    -- Result
    outcome          VARCHAR(20),                 -- greened | stopped | session_end | open
    locked_pnl_gbp   DECIMAL(10,4),
    -- Signal at entry
    wom_ratio        DECIMAL(10,4),
    wom_confidence   VARCHAR(10),
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    closed_at        TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_trades_session   ON trades(session_id);
CREATE INDEX IF NOT EXISTS idx_trades_market    ON trades(market_id);
CREATE INDEX IF NOT EXISTS idx_trades_created   ON trades(created_at);
CREATE INDEX IF NOT EXISTS idx_tsessions_status ON trading_sessions(status);
