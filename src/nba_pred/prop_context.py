"""Single source of truth for real point-in-time player prop context features.

Replaces hardcoded placeholders (113.0 DRtg, 99.5 pace, 48h rest, 0.0 vacant minutes)
with strictly ASOF lagged values from DuckDB (`games`, `team_game_logs`, `travel_context`,
`availability`, `player_game_logs`, `dim_players`). Fails loudly if required game/team
ratings cannot be resolved — never silently substitutes league averages.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nba_lab.core import DATA, db


def _resolve_player_team(con, game_id: str, player_id: str, game_date: str, home_tid: str, away_tid: str) -> str:
    """Resolve player's team for a given game (preferring actual log if historical, else active roster)."""
    log_row = con.execute(
        "SELECT team_id FROM player_game_logs WHERE game_id = ? AND player_id = ? LIMIT 1",
        [game_id, player_id],
    ).fetchone()
    if log_row and str(log_row[0]) in (home_tid, away_tid):
        return str(log_row[0])

    prior_row = con.execute(
        """
        SELECT team_id FROM player_game_logs
        WHERE player_id = ? AND game_date < ?::DATE
        ORDER BY game_date DESC, game_id DESC
        LIMIT 1
        """,
        [player_id, game_date],
    ).fetchone()
    if prior_row and str(prior_row[0]) in (home_tid, away_tid):
        return str(prior_row[0])

    dp_row = con.execute("SELECT team_id FROM dim_players WHERE player_id = ?", [player_id]).fetchone()
    if dp_row and str(dp_row[0]) in (home_tid, away_tid):
        return str(dp_row[0])

    raise ValueError(
        f"Cannot resolve player {player_id} to game {game_id} ({away_tid} @ {home_tid})"
    )


def _lagged_team_ema10(con, team_id: str, before_date: str, min_season: int) -> dict[str, float]:
    tdf = con.execute(
        """
        SELECT game_date, off_rating, def_rating, pace
        FROM team_game_logs
        WHERE team_id = ? AND season >= ? AND game_date < ?::DATE
          AND off_rating IS NOT NULL AND def_rating IS NOT NULL AND pace IS NOT NULL
        ORDER BY game_date ASC, game_id ASC
        """,
        [team_id, min_season, before_date],
    ).df()
    if tdf.empty:
        raise ValueError(f"No prior team_game_logs found for team {team_id} before {before_date}")
    out: dict[str, float] = {}
    for col in ("off_rating", "def_rating", "pace"):
        ema = float(tdf[col].astype(float).ewm(span=10, min_periods=1).mean().iloc[-1])
        if not np.isfinite(ema):
            raise ValueError(f"Non-finite {col} EMA10 for team {team_id} before {before_date}")
        out[col] = ema
    return out


def _asof_vacant_minutes(
    con,
    game_id: str,
    team_id: str,
    game_season: int,
    decision_time: datetime,
    before_date: str,
) -> float:
    """Compute vacant team minutes from ASOF availability (tip - 60m), matching props.py weights."""
    rows = con.execute(
        """
        WITH latest_avail AS (
            SELECT a.player_id, LOWER(a.status) AS status,
                   ROW_NUMBER() OVER (PARTITION BY a.player_id ORDER BY a.known_at DESC, a.record_id) AS rn
            FROM availability a
            WHERE a.game_id = ? AND a.team_id = ?
              AND a.known_at IS NOT NULL AND a.known_at <= ?
        ), prior_min AS (
            SELECT player_id, AVG(min) AS avg_min
            FROM player_game_logs
            WHERE season >= ? AND game_date < ?::DATE AND min > 0
            GROUP BY player_id
        )
        SELECT la.status, COALESCE(pm.avg_min, 18.0) AS avg_min
        FROM latest_avail la
        LEFT JOIN prior_min pm ON pm.player_id = la.player_id
        WHERE la.rn = 1
        """,
        [game_id, team_id, decision_time, max(2019, game_season - 1), before_date],
    ).fetchall()

    weights = {"out": 1.0, "suspension": 1.0, "doubtful": 0.75, "questionable": 0.25}
    raw_vacant = sum(float(avg_m) * weights.get(str(st), 0.0) for st, avg_m in rows)

    # Return raw vacant minutes clipped to props.py range [-12, 36] relative to team baseline
    base_row = con.execute(
        """
        WITH per_g AS (
            SELECT a.game_id, a.player_id, LOWER(a.status) AS status,
                   ROW_NUMBER() OVER (PARTITION BY a.game_id, a.player_id ORDER BY a.known_at DESC, a.record_id) AS rn
            FROM availability a
            JOIN games g ON g.game_id = a.game_id
            WHERE a.team_id = ? AND g.game_date < ?::DATE AND g.season >= ?
              AND a.known_at IS NOT NULL AND a.known_at <= g.scheduled_start - INTERVAL '60 minutes'
        ), prior_min AS (
            SELECT player_id, AVG(min) AS avg_min
            FROM player_game_logs
            WHERE season >= ? AND game_date < ?::DATE AND min > 0
            GROUP BY player_id
        ), game_vac AS (
            SELECT pg.game_id,
                   SUM(COALESCE(pm.avg_min, 18.0) * CASE
                       WHEN pg.status IN ('out', 'suspension') THEN 1.0
                       WHEN pg.status = 'doubtful' THEN 0.75
                       WHEN pg.status = 'questionable' THEN 0.25
                       ELSE 0.0 END) AS vac
            FROM per_g pg
            LEFT JOIN prior_min pm ON pm.player_id = pg.player_id
            WHERE pg.rn = 1
            GROUP BY pg.game_id
        )
        SELECT AVG(vac) FROM game_vac
        """,
        [team_id, before_date, max(2019, game_season - 1), max(2019, game_season - 1), before_date],
    ).fetchone()
    baseline = float(base_row[0]) if base_row and base_row[0] is not None else 0.0
    delta_vac = float(np.clip(raw_vacant - baseline, -12.0, 36.0))
    return delta_vac


def build_prop_context(
    game_id: str,
    player_id: str,
    asof_time: datetime | str | None = None,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Build real, strictly ASOF context dict for `build_upcoming_player_snapshots`."""
    target = Path(db_path or (DATA / "nba.duckdb"))
    if not target.exists():
        raise FileNotFoundError(f"Warehouse not found: {target}")

    con = db(target, read_only=True)
    try:
        grow = con.execute(
            """
            SELECT game_id, season, CAST(game_date AS VARCHAR) AS game_date,
                   game_type, home_team_id, away_team_id, scheduled_start
            FROM games
            WHERE game_id = ?
            """,
            [str(game_id)],
        ).fetchone()
        if not grow:
            raise ValueError(f"Game not found in warehouse: {game_id}")

        _gid, season, game_date, game_type, home_tid, away_tid, sched_start = grow
        season = int(season)
        game_date_str = str(game_date)[:10]
        home_tid = str(home_tid)
        away_tid = str(away_tid)

        team_id = _resolve_player_team(con, str(game_id), str(player_id), game_date_str, home_tid, away_tid)
        is_home = team_id == home_tid
        opp_team_id = away_tid if is_home else home_tid

        if asof_time is not None:
            asof_dt = pd.Timestamp(asof_time)
            asof_dt = (asof_dt.tz_localize("UTC") if asof_dt.tzinfo is None else asof_dt.tz_convert("UTC")).to_pydatetime()
        elif sched_start is not None:
            st = pd.Timestamp(sched_start)
            st = st.tz_localize("UTC") if st.tzinfo is None else st.tz_convert("UTC")
            asof_dt = (st - timedelta(minutes=60)).to_pydatetime()
        else:
            asof_dt = datetime.now(timezone.utc)

        min_season = max(2019, season - 1)
        team_ema = _lagged_team_ema10(con, team_id, game_date_str, min_season)
        opp_ema = _lagged_team_ema10(con, opp_team_id, game_date_str, min_season)

        tr_row = con.execute(
            """
            SELECT rest_hours, is_b2b, games_in_4d
            FROM travel_context
            WHERE game_id = ? AND team_id = ?
            LIMIT 1
            """,
            [str(game_id), team_id],
        ).fetchone()
        if not tr_row or tr_row[0] is None:
            # Compute strictly from prior schedule if travel_context lacks this game
            prev_row = con.execute(
                """
                SELECT MAX(scheduled_start) FROM games
                WHERE (home_team_id = ? OR away_team_id = ?)
                  AND game_date < ?::DATE AND scheduled_start IS NOT NULL
                """,
                [team_id, team_id, game_date_str],
            ).fetchone()
            if prev_row and prev_row[0] is not None and sched_start is not None:
                cur_t = pd.Timestamp(sched_start).tz_convert("UTC") if pd.Timestamp(sched_start).tzinfo else pd.Timestamp(sched_start).tz_localize("UTC")
                prv_t = pd.Timestamp(prev_row[0]).tz_convert("UTC") if pd.Timestamp(prev_row[0]).tzinfo else pd.Timestamp(prev_row[0]).tz_localize("UTC")
                rest_hours = float(np.clip((cur_t - prv_t).total_seconds() / 3600.0, 12.0, 144.0))
                is_b2b = bool(rest_hours <= 30.0)
            else:
                raise ValueError(f"Cannot resolve travel_context rest_hours for game={game_id}, team={team_id}")
        else:
            rest_hours = float(np.clip(tr_row[0], 12.0, 144.0))
            is_b2b = bool(tr_row[1]) if tr_row[1] is not None else bool(rest_hours <= 30.0)

        delta_vac = _asof_vacant_minutes(con, str(game_id), team_id, season, asof_dt, game_date_str)
    finally:
        con.close()

    return {
        "game_id": str(game_id),
        "game_date": game_date_str,
        "player_id": str(player_id),
        "team_id": team_id,
        "opp_team_id": opp_team_id,
        "is_home": bool(is_home),
        "opp_def_rating_ema10": round(float(opp_ema["def_rating"]), 4),
        "expected_game_pace": round(float(0.5 * (team_ema["pace"] + opp_ema["pace"])), 4),
        "expected_team_ortg": round(float(0.5 * (team_ema["off_rating"] + opp_ema["def_rating"])), 4),
        "rest_hours": round(rest_hours, 2),
        "is_b2b": bool(is_b2b),
        "delta_vacant_minutes": round(delta_vac, 3),
        "is_playoff": bool(str(game_type or "").lower() == "playoffs"),
    }
