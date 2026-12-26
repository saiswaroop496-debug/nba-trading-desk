"""Download shufinskiy/nba_data archives with fixed offense_team_id, FT/points/fouls, and natural keys."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import tarfile
from pathlib import Path

import pandas as pd

from nba_lab.core import DATA, ROOT, db, download, insert_df, now, provenance, record_id, temporal
from nba_lab.reference import resolve_team_id

CONFIG = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))


def clock(s: str) -> float:
    parts = [float(x) for x in s.split(":")]
    if len(parts) == 3:
        h, m, sec = parts
    elif len(parts) == 2:
        h = 0.0
        m, sec = parts
    else:
        raise ValueError(s)
    return 3600.0 * h + 60.0 * m + sec


def fetch_archive(key: str, refresh: bool = False) -> Path:
    path = DATA / "raw" / "nba_data" / f"{key}.tar.xz"
    if path.exists() and not refresh:
        return path
    manifest, _ = download(CONFIG["nba_data_manifest"], DATA / "raw" / "nba_data" / "list_data.txt")
    entries = dict(line.split("=", 1) for line in manifest.read_text(encoding="utf-8").splitlines() if "=" in line)
    if key not in entries:
        raise KeyError(f"{key} not in shufinskiy manifest")
    download(entries[key], path)
    return path


def _parse_ft_and_fouls(text: str) -> tuple[int, int, int]:
    fta = len(re.findall(r"Free Throw", text, flags=re.IGNORECASE))
    ft_miss = len(re.findall(r"MISS[^\n]*Free Throw", text, flags=re.IGNORECASE))
    ftm = max(0, fta - ft_miss)
    fouls = len(re.findall(r"\bFOUL\b", text, flags=re.IGNORECASE))
    return fta, ftm, fouls


def normalize(
    archive: Path,
    key: str,
    games: set[str] | None,
    sid: str,
    t,
    game_teams: dict[str, tuple[str | None, str | None]] | None = None,
) -> tuple[list[dict], list[dict]]:
    poss: dict[tuple, dict] = {}
    shots: list[dict] = []
    game_teams = game_teams or {}
    with tarfile.open(archive, "r:xz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".csv")]
        if len(members) != 1:
            raise ValueError("Expected a single CSV archive member")
        with tar.extractfile(members[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            for r in reader:
                gid = (r.get("GAMEID") or r.get("GAME_ID", "")).zfill(10)
                if games is not None and gid not in games:
                    continue
                if key.startswith("pbpstats"):
                    k = (gid, int(r["PERIOD"]), r["STARTTIME"], r["ENDTIME"], r["OPPONENT"], r["STARTTYPE"])
                    if k not in poss:
                        def_id = resolve_team_id(k[4]) or k[4]
                        h_id, a_id = game_teams.get(gid, (None, None))
                        off_id = None
                        if h_id and a_id:
                            if def_id == h_id:
                                off_id = a_id
                            elif def_id == a_id:
                                off_id = h_id
                        events_txt = r.get("EVENTS") or r.get("DESCRIPTION") or ""
                        fg2a = int(r["FG2A"])
                        fg2m = int(r["FG2M"])
                        fg3a = int(r["FG3A"])
                        fg3m = int(r["FG3M"])
                        fta, ftm, fouls = _parse_ft_and_fouls(events_txt)
                        poss[k] = dict(
                            record_id=record_id("shufinskiy/pbpstats", *k),
                            source_id=sid,
                            game_id=gid,
                            period=k[1],
                            clock_start=clock(k[2]),
                            clock_end=clock(k[3]),
                            offense_team_id=off_id,
                            defense_team=def_id,
                            start_score_differential=int(r["STARTSCOREDIFFERENTIAL"]),
                            start_type=r["STARTTYPE"],
                            fg2a=fg2a,
                            fg2m=fg2m,
                            fg3a=fg3a,
                            fg3m=fg3m,
                            fta=fta,
                            ftm=ftm,
                            points_scored=2 * fg2m + 3 * fg3m + ftm,
                            offensive_rebounds=int(r["OFFENSIVEREBOUNDS"]),
                            turnovers=int(r["TURNOVERS"]),
                            fouls_drawn=fouls,
                            events_text=events_txt,
                            payload=None,
                            **temporal(t, precision="game_clock_second"),
                        )
                    else:
                        desc = r.get("DESCRIPTION") or ""
                        if desc and desc not in poss[k]["events_text"]:
                            poss[k]["events_text"] += "\n" + desc
                            fta, ftm, fouls = _parse_ft_and_fouls(poss[k]["events_text"])
                            poss[k]["fta"] = fta
                            poss[k]["ftm"] = ftm
                            poss[k]["fouls_drawn"] = fouls
                            poss[k]["points_scored"] = 2 * poss[k]["fg2m"] + 3 * poss[k]["fg3m"] + ftm
                else:
                    shots.append(
                        dict(
                            record_id=record_id("shufinskiy/shotdetail", gid, r["GAME_EVENT_ID"]),
                            source_id=sid,
                            game_id=gid,
                            source_event_id=r["GAME_EVENT_ID"],
                            player_id=r["PLAYER_ID"],
                            team_id=r["TEAM_ID"],
                            period=int(r["PERIOD"]),
                            clock_seconds=60.0 * int(r["MINUTES_REMAINING"]) + float(r["SECONDS_REMAINING"]),
                            made=bool(int(r["SHOT_MADE_FLAG"])),
                            shot_value=3 if r["SHOT_TYPE"].startswith("3") else 2,
                            action_type=r["ACTION_TYPE"],
                            zone_basic=r["SHOT_ZONE_BASIC"],
                            zone_area=r["SHOT_ZONE_AREA"],
                            distance_feet=float(r["SHOT_DISTANCE"]),
                            x_tenths_feet=float(r["LOC_X"]),
                            y_tenths_feet=float(r["LOC_Y"]),
                            defender_distance_feet=None,
                            payload=None,
                            **temporal(t, precision="game_clock_second"),
                        )
                    )
    return list(poss.values()), shots


def run(seasons: list[int], games: list[str] | None, all_games: bool = False, refresh: bool = False) -> dict:
    t = now()
    con = db()
    counts: dict[str, dict[str, int]] = {}
    selected = set(g.zfill(10) for g in games) if games else (None if all_games else set(CONFIG["default_demo_games"]))
    game_teams = {
        str(r[0]): (str(r[1]) if r[1] else None, str(r[2]) if r[2] else None)
        for r in con.execute("SELECT game_id, home_team_id, away_team_id FROM games").fetchall()
    }
    for end_year in seasons:
        for prefix in ["pbpstats", "shotdetail"]:
            key = f"{prefix}_{end_year - 1}"
            try:
                path = fetch_archive(key, refresh)
            except KeyError as exc:
                print(f"[warn] {exc}")
                continue
            sid = provenance(
                con,
                source=f"shufinskiy/{key}",
                url=f"https://github.com/shufinskiy/nba_data/blob/main/datasets/{key}.tar.xz",
                path=path,
                ingested_at=t,
                license_note="Repository code Apache-2.0; data rights not separately established.",
                notes="Retrospective dump; natural-key idempotent upsert.",
            )
            poss, shots = normalize(path, key, selected, sid, t, game_teams)
            counts[key] = {
                "possessions": insert_df(con, "possessions", pd.DataFrame(poss)),
                "shots": insert_df(con, "shots", pd.DataFrame(shots)),
            }
    con.close()
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seasons", nargs="+", type=int, default=CONFIG["default_seasons"])
    p.add_argument("--games", nargs="+")
    p.add_argument("--all-games", action="store_true")
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.seasons, a.games, a.all_games, a.refresh), indent=2))


if __name__ == "__main__":
    main()
