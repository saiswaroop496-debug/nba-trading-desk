-- Bi-temporal NBA research & trading warehouse.
-- NULL means unknown, never zero or invented.
-- known_at = earliest defensible source-availability time; ingested_at = our observation time.
-- Retrospective records (boxscores, game logs, daily odds summaries, rotations, shots) have known_at NULL
-- and MUST NOT enter pregame ASOF features.

CREATE TABLE IF NOT EXISTS source_documents (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    source_url VARCHAR NOT NULL,
    local_path VARCHAR,
    sha256 VARCHAR,
    bytes BIGINT,
    source_modified VARCHAR,
    license_note VARCHAR,
    notes VARCHAR,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS dim_teams (
    team_id VARCHAR PRIMARY KEY,
    abbreviation VARCHAR NOT NULL,
    full_name VARCHAR NOT NULL,
    nickname VARCHAR,
    city VARCHAR,
    state VARCHAR,
    arena_name VARCHAR,
    latitude DOUBLE,
    longitude DOUBLE,
    altitude_m DOUBLE,
    timezone VARCHAR,
    aliases VARCHAR[]
);

CREATE TABLE IF NOT EXISTS dim_players (
    player_id VARCHAR PRIMARY KEY,
    full_name VARCHAR NOT NULL,
    first_name VARCHAR,
    last_name VARCHAR,
    position VARCHAR,
    height_inches DOUBLE,
    weight_lbs DOUBLE,
    draft_year INTEGER,
    is_active BOOLEAN,
    team_id VARCHAR
);

CREATE TABLE IF NOT EXISTS games (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    season INTEGER,
    game_type VARCHAR,
    game_date DATE,
    home_team_id VARCHAR,
    away_team_id VARCHAR,
    scheduled_start TIMESTAMPTZ,
    arena_name VARCHAR,
    arena_city VARCHAR,
    arena_state VARCHAR,
    neutral_site BOOLEAN,
    status VARCHAR,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

-- Retrospective team-level game box scores & efficiency outcomes (known_at = NULL).
CREATE TABLE IF NOT EXISTS team_game_logs (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    season INTEGER,
    game_date DATE,
    team_id VARCHAR NOT NULL,
    opp_team_id VARCHAR,
    is_home BOOLEAN,
    win BOOLEAN,
    min DOUBLE,
    pts INTEGER,
    plus_minus INTEGER,
    fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER, ftm INTEGER, fta INTEGER,
    oreb INTEGER, dreb INTEGER, reb INTEGER, ast INTEGER, tov INTEGER, stl INTEGER, blk INTEGER, pf INTEGER, pfd INTEGER,
    off_rating DOUBLE, def_rating DOUBLE, net_rating DOUBLE,
    efg_pct DOUBLE, ts_pct DOUBLE, pace DOUBLE, poss DOUBLE,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

-- Retrospective player-level game box scores & prop targets (known_at = NULL).
CREATE TABLE IF NOT EXISTS player_game_logs (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    season INTEGER,
    game_date DATE,
    player_id VARCHAR NOT NULL,
    team_id VARCHAR NOT NULL,
    opp_team_id VARCHAR,
    is_home BOOLEAN,
    win BOOLEAN,
    min DOUBLE,
    pts INTEGER, reb INTEGER, ast INTEGER, fg3m INTEGER, fg3a INTEGER,
    fgm INTEGER, fga INTEGER, ftm INTEGER, fta INTEGER,
    oreb INTEGER, dreb INTEGER, tov INTEGER, stl INTEGER, blk INTEGER, pf INTEGER, pfd INTEGER,
    plus_minus INTEGER,
    usg_pct DOUBLE, off_rating DOUBLE, def_rating DOUBLE, net_rating DOUBLE,
    ts_pct DOUBLE, efg_pct DOUBLE, pace DOUBLE, poss DOUBLE,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

-- Seasonal openRAPM player impact priors.
CREATE TABLE IF NOT EXISTS openrapm (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    season INTEGER NOT NULL,
    player_id VARCHAR NOT NULL,
    possessions DOUBLE,
    o_rating DOUBLE,
    d_rating DOUBLE,
    rating DOUBLE,
    o_box_adj DOUBLE,
    d_box_adj DOUBLE,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS daily_odds (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR,
    game_key VARCHAR NOT NULL,
    game_date DATE NOT NULL,
    home_team VARCHAR,
    away_team VARCHAR,
    provider VARCHAR NOT NULL,
    market VARCHAR NOT NULL,
    selection VARCHAR NOT NULL,
    price_role VARCHAR NOT NULL,
    line DOUBLE,
    american_price INTEGER,
    decimal_price DOUBLE,
    settlement VARCHAR, -- OUTCOME: never a model input.
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS market_quotes (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    source_document_id VARCHAR,
    provider_event_id VARCHAR NOT NULL,
    game_id VARCHAR,
    bookmaker VARCHAR NOT NULL,
    market VARCHAR NOT NULL,
    period VARCHAR NOT NULL,
    selection VARCHAR NOT NULL,
    player_name VARCHAR,
    player_id VARCHAR,
    line DOUBLE,
    decimal_price DOUBLE NOT NULL,
    source_updated_at TIMESTAMPTZ,
    observed_at TIMESTAMPTZ NOT NULL,
    max_stake DOUBLE,
    stake_currency VARCHAR,
    is_live BOOLEAN,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

-- Exchange-native orderbook snapshots (bid/ask/depth/commission/live game state).
CREATE TABLE IF NOT EXISTS exchange_orderbook (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL,
    market_ticker VARCHAR NOT NULL,
    game_id VARCHAR,
    market VARCHAR NOT NULL,
    period VARCHAR NOT NULL,
    selection VARCHAR NOT NULL,
    player_id VARCHAR,
    line DOUBLE,
    side VARCHAR NOT NULL, -- 'back'/'lay' or 'yes'/'no'
    best_bid_prob DOUBLE,
    best_ask_prob DOUBLE,
    bid_size DOUBLE,
    ask_size DOUBLE,
    mid_prob DOUBLE,
    microprice_prob DOUBLE,
    commission_rate DOUBLE,
    is_live BOOLEAN NOT NULL DEFAULT FALSE,
    period_num INTEGER,
    clock_seconds DOUBLE,
    home_score INTEGER,
    away_score INTEGER,
    observed_at TIMESTAMPTZ NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

-- Live in-game scoreboard/state snapshots from NBA CDN.
CREATE TABLE IF NOT EXISTS live_game_state (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    period INTEGER NOT NULL,
    clock_seconds DOUBLE NOT NULL,
    home_score INTEGER NOT NULL,
    away_score INTEGER NOT NULL,
    home_fouls INTEGER,
    away_fouls INTEGER,
    home_timeouts INTEGER,
    away_timeouts INTEGER,
    game_status INTEGER,
    observed_at TIMESTAMPTZ NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS availability (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    player_id VARCHAR NOT NULL,
    team_id VARCHAR,
    report_time TIMESTAMPTZ NOT NULL,
    status VARCHAR NOT NULL,
    reason VARCHAR,
    detail VARCHAR,
    source_kind VARCHAR NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS lineup_observations (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    player_id VARCHAR NOT NULL,
    team_id VARCHAR,
    starter BOOLEAN,
    played BOOLEAN,
    status VARCHAR,
    reason VARCHAR,
    confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS player_stints (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    player_id VARCHAR NOT NULL,
    team_id VARCHAR NOT NULL,
    period INTEGER NOT NULL,
    clock_in_seconds DOUBLE NOT NULL,
    clock_out_seconds DOUBLE NOT NULL,
    matches_box_score BOOLEAN,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS lineup_intervals (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    period INTEGER NOT NULL,
    clock_start DOUBLE NOT NULL,
    clock_end DOUBLE NOT NULL,
    home_player_ids VARCHAR[] NOT NULL,
    away_player_ids VARCHAR[] NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS possessions (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    period INTEGER NOT NULL,
    clock_start DOUBLE NOT NULL,
    clock_end DOUBLE NOT NULL,
    offense_team_id VARCHAR,
    defense_team VARCHAR,
    start_score_differential INTEGER,
    start_type VARCHAR,
    fg2a INTEGER, fg2m INTEGER, fg3a INTEGER, fg3m INTEGER,
    fta INTEGER, ftm INTEGER, points_scored INTEGER,
    offensive_rebounds INTEGER, turnovers INTEGER, fouls_drawn INTEGER,
    events_text VARCHAR,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS shots (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    source_event_id VARCHAR NOT NULL,
    player_id VARCHAR NOT NULL,
    team_id VARCHAR,
    period INTEGER NOT NULL,
    clock_seconds DOUBLE NOT NULL,
    made BOOLEAN NOT NULL,
    shot_value INTEGER,
    action_type VARCHAR,
    zone_basic VARCHAR,
    zone_area VARCHAR,
    distance_feet DOUBLE,
    x_tenths_feet DOUBLE,
    y_tenths_feet DOUBLE,
    defender_distance_feet DOUBLE, -- NULL: not supplied by free source.
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS official_assignments (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_label VARCHAR NOT NULL,
    game_id VARCHAR,
    assignment_date DATE NOT NULL,
    official_name VARCHAR NOT NULL,
    official_number VARCHAR,
    role VARCHAR NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS venues (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    arena_name VARCHAR NOT NULL,
    latitude DOUBLE,
    longitude DOUBLE,
    altitude_m DOUBLE,
    timezone VARCHAR,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS travel_context (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    team_id VARCHAR NOT NULL,
    previous_game_id VARCHAR,
    rest_hours DOUBLE,
    is_b2b BOOLEAN,
    games_in_4d INTEGER,
    games_in_6d INTEGER,
    distance_km DOUBLE,
    timezone_shift_hours DOUBLE,
    altitude_change_m DOUBLE,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS incentive_flags (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    game_id VARCHAR NOT NULL,
    team_id VARCHAR,
    player_id VARCHAR,
    flag VARCHAR NOT NULL,
    flag_value VARCHAR,
    rationale VARCHAR,
    rule_version VARCHAR,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS orders (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    client_order_id VARCHAR NOT NULL,
    game_id VARCHAR,
    provider_event_id VARCHAR,
    bookmaker VARCHAR NOT NULL,
    market VARCHAR NOT NULL,
    selection VARCHAR NOT NULL,
    line DOUBLE,
    requested_decimal_price DOUBLE NOT NULL,
    quoted_decimal_price DOUBLE NOT NULL,
    quote_observed_at TIMESTAMPTZ NOT NULL,
    requested_stake DOUBLE NOT NULL,
    currency VARCHAR NOT NULL,
    max_stake DOUBLE,
    sent_at TIMESTAMPTZ NOT NULL,
    acknowledged_at TIMESTAMPTZ,
    status VARCHAR NOT NULL,
    rejection_code VARCHAR,
    is_paper BOOLEAN NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE TABLE IF NOT EXISTS fills (
    record_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    client_order_id VARCHAR NOT NULL,
    provider_fill_id VARCHAR NOT NULL,
    filled_stake DOUBLE NOT NULL,
    fill_decimal_price DOUBLE NOT NULL,
    closing_decimal_price DOUBLE,
    closing_observed_at TIMESTAMPTZ,
    filled_at TIMESTAMPTZ NOT NULL,
    is_paper BOOLEAN NOT NULL,
    event_time TIMESTAMPTZ,
    valid_from TIMESTAMPTZ,
    valid_to TIMESTAMPTZ,
    known_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL,
    knowledge_basis VARCHAR NOT NULL,
    time_precision VARCHAR NOT NULL,
    payload JSON
);

CREATE INDEX IF NOT EXISTS availability_asof ON availability(game_id, player_id, known_at);
CREATE INDEX IF NOT EXISTS quotes_asof ON market_quotes(provider_event_id, bookmaker, market, selection, known_at);
CREATE INDEX IF NOT EXISTS exchange_asof ON exchange_orderbook(exchange, game_id, market, selection, known_at);
CREATE INDEX IF NOT EXISTS team_logs_game ON team_game_logs(game_id, team_id);
CREATE INDEX IF NOT EXISTS player_logs_game ON player_game_logs(game_id, player_id);
CREATE INDEX IF NOT EXISTS daily_odds_game ON daily_odds(game_id, market, price_role);
