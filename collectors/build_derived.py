"""Build conformed dimensions, verified venue geos, travel/fatigue context, ID crosswalks, and 10-man intervals."""
from __future__ import annotations

from datetime import timedelta
import json

import pandas as pd

from nba_lab.core import DATA, ROOT, SEGREGATED, db, download, insert_df, iso, now, record_id, temporal
from nba_lab.reference import (
    NBA_TEAMS,
    haversine_km,
    normalize_player_name,
    resolve_team_id,
    resolve_venue_geo,
    tz_offset_hours,
)


def _load_llimllib_player_names(seasons: range = range(2019, 2028), refresh_latest: bool = True) -> dict[str, str]:
    """Load player_id -> full_name from llimllib/nba_data player_seasons parquets."""
    cfg_path = ROOT / "config" / "sources.json"
    base = json.loads(cfg_path.read_text(encoding="utf-8")).get("llimllib_base") if cfg_path.exists() else None
    names: dict[str, str] = {}
    max_s = max(seasons)
    for season in seasons:
        path = DATA / "raw" / "llimllib" / "stats" / "player_seasons" / f"season={season}" / "data.parquet"
        if base and (not path.exists() or (refresh_latest and season == max_s)):
            url = f"{base}/stats/player_seasons/season={season}/data.parquet"
            try:
                download(url, path)
            except Exception:
                pass
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["player_id", "name"])
        for pid, name in zip(df["player_id"], df["name"]):
            if pd.notna(pid) and pd.notna(name) and str(name).strip():
                names[str(pid)] = str(name).strip()
    return names


def _load_latest_rosters(season: int = 2027, refresh: bool = True) -> dict[str, tuple[str, str | None]]:
    """Load current official NBA squad assignments (player_id -> (team_id, position)) from rosters_daily."""
    cfg_path = ROOT / "config" / "sources.json"
    base = json.loads(cfg_path.read_text(encoding="utf-8")).get("llimllib_base") if cfg_path.exists() else None
    path = DATA / "raw" / "llimllib" / "stats" / "rosters_daily" / f"season={season}" / "data.parquet"
    if base and (not path.exists() or refresh):
        url = f"{base}/stats/rosters_daily/season={season}/data.parquet"
        try:
            download(url, path)
        except Exception:
            pass
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    if df.empty or "as_of_date" not in df.columns:
        return {}
    latest = df[df["as_of_date"] == df["as_of_date"].max()]
    rosters: dict[str, tuple[str, str | None]] = {}
    for pid, tid, pos in zip(latest["player_id"], latest["team_id"], latest.get("position", pd.Series([None] * len(latest)))):
        if pd.notna(pid) and pd.notna(tid):
            rosters[str(pid)] = (str(tid), str(pos).strip() if pd.notna(pos) and str(pos).strip() else None)
    return rosters


def _seed_dimensions(con, t, refresh_rosters: bool = True) -> dict[str, int]:
    team_rows = [
        dict(
            team_id=tid,
            abbreviation=abbr,
            full_name=name,
            nickname=name.split()[-1],
            city=name.rsplit(" ", 1)[0],
            state=None,
            arena_name=arena,
            latitude=lat,
            longitude=lon,
            altitude_m=alt,
            timezone=tz,
            aliases=aliases,
        )
        for tid, abbr, name, arena, lat, lon, alt, tz, aliases in NBA_TEAMS
    ]
    n_teams = insert_df(con, "dim_teams", pd.DataFrame(team_rows))

    llimllib_names = _load_llimllib_player_names(refresh_latest=refresh_rosters)
    latest_rosters = _load_latest_rosters(2027, refresh=refresh_rosters)
    log_team_rows = con.execute(
        """
        SELECT player_id, ARG_MAX(team_id, game_date) AS team_id
        FROM player_game_logs
        WHERE season >= 2026 AND team_id IS NOT NULL
        GROUP BY player_id
        """
    ).fetchall()
    log_team_map = {str(pid): str(tid) for pid, tid in log_team_rows}

    players_path = SEGREGATED / "01_dimensions" / "players.parquet"
    p_frames = []
    if players_path.exists():
        raw_p = pd.read_parquet(players_path)
        p_df = pd.DataFrame()
        p_df["player_id"] = raw_p["player_id"].astype(str)
        p_df["full_name"] = [
            llimllib_names.get(pid, str(fn)) for pid, fn in zip(p_df["player_id"], raw_p["full_name"])
        ]
        p_df["first_name"] = raw_p.get("first_name")
        p_df["last_name"] = raw_p.get("last_name")
        base_pos = raw_p.get("position")
        p_df["position"] = [
            latest_rosters[pid][1] if (pid in latest_rosters and latest_rosters[pid][1]) else pos
            for pid, pos in zip(p_df["player_id"], base_pos)
        ]
        p_df["height_inches"] = None
        p_df["weight_lbs"] = pd.to_numeric(raw_p.get("weight"), errors="coerce")
        p_df["draft_year"] = pd.to_numeric(raw_p.get("draft_year"), errors="coerce").astype("Int64")
        base_tid = raw_p["team_id"].astype("string").where(raw_p["team_id"].notna(), None)
        p_df["team_id"] = [
            latest_rosters[pid][0] if pid in latest_rosters else log_team_map.get(pid, tid)
            for pid, tid in zip(p_df["player_id"], base_tid)
        ]
        p_df["is_active"] = [
            (pid in latest_rosters) if latest_rosters else bool(act)
            for pid, act in zip(p_df["player_id"], raw_p.get("is_active").fillna(False))
        ]
        p_frames.append(p_df)

    # Resolve any unresolved 'espn:<Full Name>' player_ids in availability against canonical numeric player_ids
    base_name_to_pid: dict[str, str] = {}
    if p_frames:
        base_df = pd.concat(p_frames, ignore_index=True)
        for pid, fn in zip(base_df["player_id"], base_df["full_name"]):
            nrm = normalize_player_name(str(fn))
            if nrm and not str(pid).startswith("espn:") and nrm not in base_name_to_pid:
                base_name_to_pid[nrm] = str(pid)
    if base_name_to_pid:
        espn_av = con.execute(
            "SELECT DISTINCT player_id FROM availability WHERE player_id LIKE 'espn:%'"
        ).fetchall()
        for (espn_pid,) in espn_av:
            raw_nm = str(espn_pid).split(":", 1)[1]
            canon_pid = base_name_to_pid.get(normalize_player_name(raw_nm))
            if canon_pid:
                con.execute(
                    "UPDATE availability SET player_id = ? WHERE player_id = ?",
                    [canon_pid, espn_pid],
                )
        con.execute("DELETE FROM dim_players WHERE player_id LIKE 'espn:%'")

    # Also register any newer player_ids seen in latest_rosters, player_game_logs, or remaining availability
    known_ids = set(p_frames[0]["player_id"]) if p_frames else set()
    extra_rows = con.execute(
        """
        SELECT player_id, ARG_MAX(team_id, dt) AS team_id FROM (
            SELECT player_id, team_id, game_date AS dt FROM player_game_logs WHERE player_id IS NOT NULL AND team_id IS NOT NULL
            UNION ALL
            SELECT player_id, team_id, CAST(report_time AS DATE) AS dt FROM availability WHERE player_id IS NOT NULL AND team_id IS NOT NULL
        )
        GROUP BY player_id
        """
    ).fetchall()
    extra_map = {str(pid): (str(tid) if tid else None) for pid, tid in extra_rows}
    for pid, (tid, _pos) in latest_rosters.items():
        extra_map[pid] = tid

    extra = []
    for spid, tid in extra_map.items():
        if spid in known_ids:
            continue
        resolved_name = llimllib_names.get(spid)
        if not resolved_name and str(spid).startswith("espn:"):
            resolved_name = str(spid).split(":", 1)[1].strip()
        if resolved_name:
            parts = resolved_name.split(" ", 1)
            first_name = parts[0]
            last_name = parts[1] if len(parts) > 1 else None
        else:
            resolved_name = f"Player {spid}"
            first_name = None
            last_name = None
        roster_entry = latest_rosters.get(spid)
        extra.append(
            dict(
                player_id=spid,
                full_name=resolved_name,
                first_name=first_name,
                last_name=last_name,
                position=roster_entry[1] if roster_entry else None,
                height_inches=None,
                weight_lbs=None,
                draft_year=None,
                is_active=bool(roster_entry is not None),
                team_id=roster_entry[0] if roster_entry else tid,
            )
        )
    if extra:
        p_frames.append(pd.DataFrame(extra))
    n_players = insert_df(con, "dim_players", pd.concat(p_frames, ignore_index=True)) if p_frames else 0
    return {"dim_teams": n_teams, "dim_players": n_players, "active_roster_players": len(latest_rosters)}


def _populate_venues(con, t) -> int:
    sched_arenas = con.execute(
        "SELECT DISTINCT arena_name, arena_city, arena_state, home_team_id FROM games WHERE arena_name IS NOT NULL"
    ).df()
    rows = []
    seen = set()
    for r in sched_arenas.itertuples():
        name = str(r.arena_name).strip()
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        lat, lon, alt, tz = resolve_venue_geo(name, str(r.home_team_id) if pd.notna(r.home_team_id) else None)
        rows.append(
            dict(
                record_id=record_id("venue", name.lower()),
                source_id="derived:schedule+reference",
                arena_name=name,
                latitude=lat,
                longitude=lon,
                altitude_m=alt,
                timezone=tz,
                payload=None,
                **temporal(t, basis="reference_lookup", precision="static_geo"),
            )
        )
    # Also ensure all 30 primary team arenas exist
    for tid, _abbr, _name, arena, lat, lon, alt, tz, _aliases in NBA_TEAMS:
        if arena.lower() not in seen:
            seen.add(arena.lower())
            rows.append(
                dict(
                    record_id=record_id("venue", arena.lower()),
                    source_id="derived:reference",
                    arena_name=arena,
                    latitude=lat,
                    longitude=lon,
                    altitude_m=alt,
                    timezone=tz,
                    payload=None,
                    **temporal(t, basis="reference_lookup", precision="static_geo"),
                )
            )
    return insert_df(con, "venues", pd.DataFrame(rows)) if rows else 0


def _build_travel_context(con, t) -> int:
    # Clear old travel_context rows so preseason/all-star cleanups replace cleanly
    con.execute("DELETE FROM travel_context")
    games_df = con.execute(
        """
        SELECT game_id, game_type, home_team_id, away_team_id, scheduled_start, arena_name, neutral_site
        FROM games
        WHERE scheduled_start IS NOT NULL
          AND home_team_id IS NOT NULL
          AND away_team_id IS NOT NULL
          AND COALESCE(game_type, '') NOT IN ('all_star', 'allstar', 'preseason')
        """
    ).df()
    if games_df.empty:
        return 0

    rows_tg = []
    for r in games_df.itertuples():
        lat, lon, alt, tz = resolve_venue_geo(r.arena_name, str(r.home_team_id))
        for tid in (str(r.home_team_id), str(r.away_team_id)):
            rows_tg.append((str(r.game_id), tid, pd.Timestamp(r.scheduled_start).tz_convert("UTC"), lat, lon, alt, tz))

    tg = pd.DataFrame(rows_tg, columns=["game_id", "team_id", "scheduled_start", "lat", "lon", "alt", "tz"])
    tg = tg.sort_values(["team_id", "scheduled_start", "game_id"]).reset_index(drop=True)

    out_rows = []
    for _tid, grp in tg.groupby("team_id", sort=False):
        starts = grp["scheduled_start"].tolist()
        gids = grp["game_id"].tolist()
        lats = grp["lat"].tolist()
        lons = grp["lon"].tolist()
        alts = grp["alt"].tolist()
        tzs = grp["tz"].tolist()
        for i in range(len(grp)):
            s_cur = starts[i]
            prev_gid = gids[i - 1] if i > 0 else None
            rest_h = (s_cur - starts[i - 1]).total_seconds() / 3600.0 if i > 0 else None
            is_b2b = bool(rest_h is not None and rest_h <= 30.0)
            g4 = sum(1 for j in range(max(0, i - 4), i) if (s_cur - starts[j]).total_seconds() <= 4 * 86400 + 43200)
            g6 = sum(1 for j in range(max(0, i - 6), i) if (s_cur - starts[j]).total_seconds() <= 6 * 86400 + 43200)
            dist = None
            tz_shift = None
            alt_chg = None
            if i > 0 and pd.notna(lats[i]) and pd.notna(lats[i - 1]):
                dist = haversine_km(float(lats[i - 1]), float(lons[i - 1]), float(lats[i]), float(lons[i]))
            if i > 0 and pd.notna(alts[i]) and pd.notna(alts[i - 1]):
                alt_chg = float(alts[i]) - float(alts[i - 1])
            if i > 0 and isinstance(tzs[i], str) and isinstance(tzs[i - 1], str):
                tz_shift = tz_offset_hours(tzs[i], s_cur.to_pydatetime()) - tz_offset_hours(tzs[i - 1], starts[i - 1].to_pydatetime())
            # Schedule-derived context is known ahead of tip-off (conservatively 7 days prior).
            known_sched = s_cur - timedelta(days=7)
            out_rows.append(
                dict(
                    record_id=record_id("travel", gids[i], _tid),
                    source_id="derived:schedule",
                    game_id=gids[i],
                    team_id=_tid,
                    previous_game_id=prev_gid,
                    rest_hours=rest_h,
                    is_b2b=is_b2b,
                    games_in_4d=g4,
                    games_in_6d=g6,
                    distance_km=dist,
                    timezone_shift_hours=tz_shift,
                    altitude_change_m=alt_chg,
                    payload=None,
                    **temporal(
                        t,
                        event_time=s_cur,
                        valid_from=known_sched,
                        known_at=known_sched,
                        basis="schedule_derived",
                        precision="scheduled",
                    ),
                )
            )
    return insert_df(con, "travel_context", pd.DataFrame(out_rows)) if out_rows else 0


def _reconcile_crosswalks(con) -> dict[str, int]:
    # 1. Reconcile daily_odds.game_id for historical_compilation: exact date first, then +/-1 day fallback
    con.execute("UPDATE daily_odds SET game_id = NULL WHERE provider = 'historical_compilation'")
    con.execute(
        """
        UPDATE daily_odds AS d
        SET game_id = g.game_id
        FROM games AS g
        WHERE d.game_id IS NULL
          AND d.home_team = g.home_team_id
          AND d.away_team = g.away_team_id
          AND d.game_date = g.game_date
          AND COALESCE(g.game_type, '') NOT IN ('all_star', 'allstar', 'preseason')
        """
    )
    con.execute(
        """
        UPDATE daily_odds AS d
        SET game_id = g.game_id
        FROM games AS g
        WHERE d.game_id IS NULL
          AND d.home_team = g.home_team_id
          AND d.away_team = g.away_team_id
          AND ABS(DATE_DIFF('day', d.game_date, g.game_date)) = 1
          AND COALESCE(g.game_type, '') NOT IN ('all_star', 'allstar', 'preseason')
          AND NOT EXISTS (
              SELECT 1 FROM daily_odds d2
              WHERE d2.game_id = g.game_id AND d2.provider = d.provider
          )
        """
    )
    matched_odds = con.execute("SELECT COUNT(*) FROM daily_odds WHERE game_id IS NOT NULL").fetchone()[0]

    # 2. Reconcile official_assignments.game_id from game_label like 'BOS @ NYK'
    refs = con.execute("SELECT record_id, assignment_date, game_label FROM official_assignments WHERE game_id IS NULL").fetchall()
    updates = []
    for rid, adate, label in refs:
        if "@" not in label:
            continue
        away_tok, home_tok = [p.strip() for p in label.split("@", 1)]
        away_id = resolve_team_id(away_tok)
        home_id = resolve_team_id(home_tok)
        if not (away_id and home_id):
            continue
        match = con.execute(
            """
            SELECT game_id FROM games
            WHERE home_team_id = ? AND away_team_id = ?
              AND ABS(DATE_DIFF('day', game_date, ?::DATE)) <= 1
            LIMIT 1
            """,
            [home_id, away_id, adate],
        ).fetchone()
        if match:
            updates.append((match[0], rid))
    for gid, rid in updates:
        con.execute("UPDATE official_assignments SET game_id = ? WHERE record_id = ?", [gid, rid])

    return {"daily_odds_with_game_id": matched_odds, "refs_matched": len(updates)}


def _build_lineup_intervals(con, t) -> int:
    sql = """
    WITH boundaries AS (
        SELECT game_id, period, ROUND(clock_in_seconds, 1) AS clock FROM player_stints WHERE matches_box_score
        UNION
        SELECT game_id, period, ROUND(clock_out_seconds, 1) AS clock FROM player_stints WHERE matches_box_score
    ), segments AS (
        SELECT game_id, period, clock AS clock_start,
               LEAD(clock) OVER (PARTITION BY game_id, period ORDER BY clock) AS clock_end
        FROM boundaries
    ), mids AS (
        SELECT *, (clock_start + clock_end) / 2.0 AS midpoint
        FROM segments
        WHERE clock_end > clock_start + 0.05
    ), occupants AS (
        SELECT m.game_id, m.period, m.clock_start, m.clock_end,
               list_sort(list(DISTINCT CASE WHEN s.team_id = g.home_team_id THEN s.player_id END)) AS home_player_ids,
               list_sort(list(DISTINCT CASE WHEN s.team_id = g.away_team_id THEN s.player_id END)) AS away_player_ids
        FROM mids m
        JOIN games g ON g.game_id = m.game_id
        JOIN player_stints s
          ON s.game_id = m.game_id
         AND s.period = m.period
         AND s.clock_in_seconds <= m.midpoint
         AND m.midpoint < s.clock_out_seconds
         AND s.matches_box_score
        GROUP BY ALL
    )
    SELECT game_id, period, clock_start, clock_end, home_player_ids, away_player_ids
    FROM occupants
    WHERE len(home_player_ids) = 5 AND len(away_player_ids) = 5
    """
    frame = con.execute(sql).df()
    if frame.empty:
        return 0
    frame["record_id"] = [record_id("lineups", r.game_id, r.period, r.clock_start) for r in frame.itertuples()]
    frame["source_id"] = "derived:player_stints"
    frame["payload"] = None
    for k, v in temporal(t, basis="reconstructed_game_clock", precision="game_clock_tenth").items():
        frame[k] = v
    return insert_df(con, "lineup_intervals", frame)


def build() -> dict:
    con = db()
    t = now()
    try:
        dims = _seed_dimensions(con, t)
        v = _populate_venues(con, t)
        tr = _build_travel_context(con, t)
        xwalk = _reconcile_crosswalks(con)
        li = _build_lineup_intervals(con, t)
    finally:
        con.close()
    return {**dims, "venues": v, "travel_rows": tr, "lineup_intervals": li, **xwalk}


if __name__ == "__main__":
    print(build())
