"""Free live NBA injury collector using ESPN public injuries JSON with true collector known_at timestamps."""
from __future__ import annotations

import argparse
import json

from nba_lab.core import DATA, SESSION, db, insert, iso, now, provenance, record_id, temporal
from nba_lab.reference import resolve_team_id

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"


def collect_live_injuries() -> dict[str, int]:
    t = now()
    r = SESSION.get(ESPN_INJURIES_URL, timeout=15)
    r.raise_for_status()
    payload = r.json()
    path = DATA / "raw" / "nba_cdn" / f"espn_injuries_{t.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")

    con = db()
    sid = provenance(con, source="espn_live_injuries", url=ESPN_INJURIES_URL, path=path, ingested_at=t, notes="Live ESPN NBA injuries snapshot")

    # Map normalized player full_name -> player_id, and upcoming/today's game per team_id
    name_to_pid = {
        str(n).strip().lower(): str(pid)
        for pid, n in con.execute("SELECT player_id, full_name FROM dim_players WHERE full_name IS NOT NULL").fetchall()
    }
    today_str = t.astimezone().date().isoformat()
    upcoming_games = con.execute(
        """
        SELECT game_id, home_team_id, away_team_id, game_date
        FROM games
        WHERE scheduled_start >= ?::TIMESTAMPTZ
          AND game_date <= ?::DATE + INTERVAL '2 days'
        ORDER BY scheduled_start
        """,
        [iso(t), today_str],
    ).fetchall()

    team_next_game: dict[str, str] = {}
    for gid, h_id, a_id, _gd in upcoming_games:
        if h_id and str(h_id) not in team_next_game:
            team_next_game[str(h_id)] = str(gid)
        if a_id and str(a_id) not in team_next_game:
            team_next_game[str(a_id)] = str(gid)

    rows = []
    for team_entry in payload.get("injuries", []):
        team_name = team_entry.get("displayName")
        tid = resolve_team_id(team_name)
        gid = team_next_game.get(tid or "", f"unmatched:{today_str}")
        for inj in team_entry.get("injuries", []):
            athlete = inj.get("athlete", {})
            pname = str(athlete.get("displayName") or "").strip()
            if not pname:
                continue
            pid = name_to_pid.get(pname.lower()) or f"espn:{athlete.get('id', pname)}"
            status = str(inj.get("status") or "Questionable")
            detail = inj.get("shortComment") or inj.get("longComment")
            rep_ts = inj.get("date") or iso(t)
            rows.append(
                dict(
                    record_id=record_id("espn_live_injuries", gid, pid, status, rep_ts),
                    source_id=sid,
                    game_id=gid,
                    player_id=pid,
                    team_id=tid,
                    report_time=rep_ts,
                    status=status,
                    reason=(inj.get("details") or {}).get("type"),
                    detail=detail,
                    source_kind="espn_live_injuries",
                    payload=None,
                    **temporal(t, event_time=rep_ts, valid_from=t, known_at=t, basis="collector", precision="api_observation"),
                )
            )
    # Remove any stale post-game espn_live_injuries rows where known_at > scheduled_start
    con.execute(
        """
        DELETE FROM availability
        WHERE source_kind = 'espn_live_injuries'
          AND record_id IN (
            SELECT a.record_id
            FROM availability a
            JOIN games g ON g.game_id = a.game_id
            WHERE a.source_kind = 'espn_live_injuries'
              AND g.scheduled_start IS NOT NULL
              AND a.known_at > g.scheduled_start
          )
        """
    )
    n = insert(con, "availability", rows)
    con.close()
    return {"availability_live_rows": n}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(collect_live_injuries())


if __name__ == "__main__":
    main()
