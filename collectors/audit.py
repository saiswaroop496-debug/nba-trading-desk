"""Write warehouse coverage, data quality, and temporal-integrity audit outputs."""
from __future__ import annotations

import json

from nba_lab.core import DATA, ROOT, db


def audit() -> dict:
    con = db()
    coverage = con.execute((ROOT / "sql" / "coverage.sql").read_text(encoding="utf-8")).df()
    coverage.to_csv(DATA / "coverage.csv", index=False)
    checks = {
        "dim_teams_count": con.execute("SELECT COUNT(*) FROM dim_teams").fetchone()[0],
        "dim_players_count": con.execute("SELECT COUNT(*) FROM dim_players").fetchone()[0],
        "games_with_team_logs": con.execute("SELECT COUNT(DISTINCT game_id) FROM team_game_logs").fetchone()[0],
        "games_with_player_logs": con.execute("SELECT COUNT(DISTINCT game_id) FROM player_game_logs").fetchone()[0],
        "duplicate_stints": con.execute(
            "SELECT COUNT(*) FROM (SELECT game_id, player_id, period, clock_in_seconds, COUNT(*) n FROM player_stints GROUP BY ALL HAVING n > 1)"
        ).fetchone()[0],
        "bad_lineup_sizes": con.execute(
            "SELECT COUNT(*) FROM lineup_intervals WHERE len(home_player_ids) != 5 OR len(away_player_ids) != 5"
        ).fetchone()[0],
        "lineup_interval_games": con.execute("SELECT COUNT(DISTINCT game_id) FROM lineup_intervals").fetchone()[0],
        "stints_failed_reconciliation": con.execute(
            "SELECT COUNT(DISTINCT game_id) FROM player_stints WHERE NOT matches_box_score"
        ).fetchone()[0],
        "venues_missing_geo": con.execute(
            "SELECT COUNT(*) FROM venues WHERE latitude IS NULL OR altitude_m IS NULL OR timezone IS NULL"
        ).fetchone()[0],
        "travel_missing_distance": con.execute("SELECT COUNT(*) FROM travel_context WHERE distance_km IS NULL").fetchone()[0],
        "travel_missing_known_at": con.execute("SELECT COUNT(*) FROM travel_context WHERE known_at IS NULL").fetchone()[0],
        "daily_odds_matched_game_id": con.execute("SELECT COUNT(*) FROM daily_odds WHERE game_id IS NOT NULL").fetchone()[0],
        "daily_odds_unmatched_game_id": con.execute("SELECT COUNT(*) FROM daily_odds WHERE game_id IS NULL").fetchone()[0],
        "possessions_missing_offense_team": con.execute("SELECT COUNT(*) FROM possessions WHERE offense_team_id IS NULL").fetchone()[0],
        "retrospective_rows_with_invented_knowledge": con.execute(
            "SELECT (SELECT COUNT(*) FROM daily_odds WHERE known_at IS NOT NULL) + "
            "(SELECT COUNT(*) FROM team_game_logs WHERE known_at IS NOT NULL) + "
            "(SELECT COUNT(*) FROM player_game_logs WHERE known_at IS NOT NULL)"
        ).fetchone()[0],
        "shots_missing_defender_distance": con.execute(
            "SELECT COUNT(*) FROM shots WHERE defender_distance_feet IS NULL"
        ).fetchone()[0],
    }
    summary = {
        "coverage": coverage.to_dict("records"),
        "quality_checks": checks,
        "warning": "Free-source bi-temporal warehouse. Retrospective tables have known_at=NULL and are quarantined from ASOF pregame features.",
    }
    (DATA / "audit.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    con.close()
    return summary


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, default=str))
