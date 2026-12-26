-- Strict point-in-time ASOF query example (uses known_at, never ingested_at).
WITH cutoff AS (SELECT TIMESTAMPTZ '2024-11-12 23:00:00+00' AS decision_time)
SELECT a.game_id, a.player_id, a.status, a.reason, a.report_time,
       c.decision_time - a.report_time AS information_age
FROM availability a
CROSS JOIN cutoff c
WHERE a.known_at <= c.decision_time
QUALIFY row_number() OVER (PARTITION BY a.game_id, a.player_id ORDER BY a.known_at DESC, a.record_id) = 1
ORDER BY a.game_id, a.player_id;
