-- Run after ingestion. Unknown knowledge time is explicitly quarantined from pregame ASOF features.
WITH t(table_name, n, known, unknown) AS (
    SELECT 'source_documents', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM source_documents
    UNION ALL SELECT 'games', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM games
    UNION ALL SELECT 'team_game_logs', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM team_game_logs
    UNION ALL SELECT 'player_game_logs', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM player_game_logs
    UNION ALL SELECT 'openrapm', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM openrapm
    UNION ALL SELECT 'incentive_flags', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM incentive_flags
    UNION ALL SELECT 'daily_odds', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM daily_odds
    UNION ALL SELECT 'market_quotes', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM market_quotes
    UNION ALL SELECT 'exchange_orderbook', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM exchange_orderbook
    UNION ALL SELECT 'live_game_state', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM live_game_state
    UNION ALL SELECT 'availability', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM availability
    UNION ALL SELECT 'lineup_observations', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM lineup_observations
    UNION ALL SELECT 'player_stints', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM player_stints
    UNION ALL SELECT 'lineup_intervals', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM lineup_intervals
    UNION ALL SELECT 'possessions', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM possessions
    UNION ALL SELECT 'shots', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM shots
    UNION ALL SELECT 'official_assignments', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM official_assignments
    UNION ALL SELECT 'venues', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM venues
    UNION ALL SELECT 'travel_context', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM travel_context
    UNION ALL SELECT 'orders', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM orders
    UNION ALL SELECT 'fills', COUNT(*), COUNT(known_at), COUNT(*) - COUNT(known_at) FROM fills
) SELECT * FROM t ORDER BY table_name;
