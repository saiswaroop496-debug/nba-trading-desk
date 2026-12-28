"""Free live NBA scoreboard, game-state, and pre-tip starter collector (NBA CDN + ESPN fallback)."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import re
from zoneinfo import ZoneInfo

from nba_lab.core import DATA, SESSION, db, insert, iso, now, provenance, record_id, temporal
from nba_lab.reference import resolve_team_id

CDN_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Accept": "application/json, text/plain, */*",
}

SCOREBOARD_URL = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
BOXSCORE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


def parse_clock_iso(clock_str: str | None) -> float:
    if not clock_str:
        return 0.0
    m = re.match(r"PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", str(clock_str))
    if m:
        return float(m.group(1) or 0.0) * 60.0 + float(m.group(2) or 0.0)
    # Handle MM:SS or SS.S format (ESPN)
    if ":" in str(clock_str):
        mins, secs = str(clock_str).split(":", 1)
        return float(mins) * 60.0 + float(secs)
    try:
        return float(clock_str)
    except ValueError:
        return 0.0


def _collect_espn_fallback(con, t) -> dict[str, int]:
    r = SESSION.get(ESPN_SCOREBOARD_URL, timeout=15)
    r.raise_for_status()
    payload = r.json()
    path = DATA / "raw" / "nba_cdn" / f"espn_scoreboard_{t.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    sid = provenance(con, source="espn_live_scoreboard", url=ESPN_SCOREBOARD_URL, path=path, ingested_at=t, notes="Live ESPN scoreboard fallback")
    rows = []
    for ev in payload.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        comps = comp.get("competitors", [])
        home = next((c for c in comps if c.get("homeAway") == "home"), {})
        away = next((c for c in comps if c.get("homeAway") == "away"), {})
        h_abbr = home.get("team", {}).get("abbreviation")
        a_abbr = away.get("team", {}).get("abbreviation")
        h_id = resolve_team_id(h_abbr)
        a_id = resolve_team_id(a_abbr)
        ev_dt_raw = ev.get("date")
        gdate = str(ev_dt_raw or "")[:10]
        if ev_dt_raw:
            try:
                gdate = datetime.fromisoformat(str(ev_dt_raw).replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York")).date().isoformat()
            except Exception:
                pass
        gid = None
        if h_id and a_id and gdate:
            m = con.execute(
                "SELECT game_id FROM games WHERE home_team_id=? AND away_team_id=? AND ABS(DATE_DIFF('day', game_date, ?::DATE))<=1 ORDER BY ABS(DATE_DIFF('day', game_date, ?::DATE)) ASC LIMIT 1",
                [h_id, a_id, gdate, gdate],
            ).fetchone()
            if m:
                gid = m[0]
        st = ev.get("status", {})
        st_obj = st.get("type", {}) or {}
        st_type = st_obj.get("state", "pre")
        st_completed = bool(st_obj.get("completed", st_type == "post"))
        status_code = 1 if st_type == "pre" else (2 if st_type == "in" else (3 if st_completed else 1))
        rows.append(
            dict(
                record_id=record_id("espn_live_state", ev.get("id"), iso(t)),
                source_id=sid,
                game_id=gid or f"espn:{ev.get('id')}",
                period=int(st.get("period") or 0),
                clock_seconds=parse_clock_iso(st.get("displayClock")),
                home_score=int(home.get("score") or 0),
                away_score=int(away.get("score") or 0),
                home_fouls=None,
                away_fouls=None,
                home_timeouts=None,
                away_timeouts=None,
                game_status=status_code,
                observed_at=iso(t),
                payload=None,
                **temporal(t, event_time=t, valid_from=t, known_at=t, basis="collector", precision="espn_snapshot"),
            )
        )
    return {"live_game_state": insert(con, "live_game_state", rows), "lineup_observations": 0}


def collect_live_scoreboard() -> dict[str, int]:
    t = now()
    con = db()
    try:
        try:
            r = SESSION.get(SCOREBOARD_URL, headers=CDN_HEADERS, timeout=12)
            if r.status_code != 200 or not r.text.strip():
                return _collect_espn_fallback(con, t)
            payload = r.json()
        except Exception:
            return _collect_espn_fallback(con, t)

        games = payload.get("scoreboard", {}).get("games", [])
        if not games:
            return _collect_espn_fallback(con, t)

        path = DATA / "raw" / "nba_cdn" / f"scoreboard_{t.strftime('%Y%m%dT%H%M%S')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        sid = provenance(con, source="nba_cdn_scoreboard", url=SCOREBOARD_URL, path=path, ingested_at=t, notes="Live NBA CDN snapshot")
        state_rows, lineup_rows = [], []
        for g in games:
            gid = str(g["gameId"])
            status = int(g.get("gameStatus", 1))
            home = g.get("homeTeam", {})
            away = g.get("awayTeam", {})
            state_rows.append(
                dict(
                    record_id=record_id("nba_cdn_state", gid, iso(t)),
                    source_id=sid,
                    game_id=gid,
                    period=int(g.get("period", 0)),
                    clock_seconds=parse_clock_iso(g.get("gameClock")),
                    home_score=int(home.get("score") or 0),
                    away_score=int(away.get("score") or 0),
                    home_fouls=None,
                    away_fouls=None,
                    home_timeouts=home.get("timeoutsRemaining"),
                    away_timeouts=away.get("timeoutsRemaining"),
                    game_status=status,
                    observed_at=iso(t),
                    payload=None,
                    **temporal(t, event_time=t, valid_from=t, known_at=t, basis="collector", precision="cdn_snapshot"),
                )
            )
        return {"live_game_state": insert(con, "live_game_state", state_rows), "lineup_observations": insert(con, "lineup_observations", lineup_rows)}
    finally:
        con.close()


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(collect_live_scoreboard())


if __name__ == "__main__":
    main()
