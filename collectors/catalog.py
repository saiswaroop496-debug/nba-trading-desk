"""Public llimllib/nba_data Parquet catalog adapter (no credentials required).
Seasons are canonical END years (2025 = 2024-25, 2027 = 2026-27).
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from nba_lab.core import DATA, ROOT, db, download, insert_df, iso, now, provenance, record_id, temporal

CONFIG = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))
DATASETS = CONFIG["catalog_datasets"]


def _safe_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def _safe_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _american_to_decimal(series: pd.Series) -> pd.Series:
    p = pd.to_numeric(series, errors="coerce")
    return p.where(p.isna() | (p == 0), p.map(lambda x: (1.0 + x / 100.0) if x > 0 else (1.0 + 100.0 / abs(x))))


def _normalize_schedule(df: pd.DataFrame, season: int, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["game_id"] = df["game_id"].astype(str)
    out["record_id"] = [record_id("llimllib/schedule", gid) for gid in out["game_id"]]
    out["source_id"] = sid
    out["season"] = int(season)
    out["game_type"] = df.get("game_type")
    out["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    out["home_team_id"] = df["home_team_id"].astype("string").where(df["home_team_id"].notna(), None)
    out["away_team_id"] = df["away_team_id"].astype("string").where(df["away_team_id"].notna(), None)
    out["scheduled_start"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    out["arena_name"] = df.get("arena_name")
    out["arena_city"] = df.get("arena_city")
    out["arena_state"] = df.get("arena_state")
    out["neutral_site"] = df.get("neutral_site").fillna(False).astype(bool)
    out["status"] = df.get("status")
    out["payload"] = None
    for k, v in temporal(t, precision="scheduled").items():
        out[k] = v
    return out


def _normalize_team_logs(df: pd.DataFrame, season: int, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["game_id"] = df["game_id"].astype(str)
    out["team_id"] = df["team_id"].astype(str)
    out["record_id"] = [record_id("llimllib/team_game_logs", g, tm) for g, tm in zip(out["game_id"], out["team_id"])]
    out["source_id"] = sid
    out["season"] = int(season)
    out["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    out["opp_team_id"] = df["opp_team_id"].astype("string").where(df["opp_team_id"].notna(), None)
    out["is_home"] = df["home"]
    out["win"] = df["win"]
    for col in ["min", "off_rating", "def_rating", "net_rating", "efg_pct", "ts_pct", "pace", "poss"]:
        out[col] = _safe_float(df[col]) if col in df.columns else None
    for col in ["pts", "plus_minus", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "tov", "stl", "blk", "pf", "pfd"]:
        out[col] = _safe_int(df[col]) if col in df.columns else None
    out["payload"] = None
    for k, v in temporal(t, precision="retrospective").items():
        out[k] = v
    return out


def _normalize_player_logs(df: pd.DataFrame, season: int, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["game_id"] = df["game_id"].astype(str)
    out["player_id"] = df["player_id"].astype(str)
    out["team_id"] = df["team_id"].astype(str)
    out["record_id"] = [record_id("llimllib/player_game_logs", g, p) for g, p in zip(out["game_id"], out["player_id"])]
    out["source_id"] = sid
    out["season"] = int(season)
    out["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
    out["opp_team_id"] = df["opp_team_id"].astype("string").where(df["opp_team_id"].notna(), None)
    out["is_home"] = df["home"]
    out["win"] = df["win"]
    for col in ["min", "usg_pct", "off_rating", "def_rating", "net_rating", "ts_pct", "efg_pct", "pace", "poss"]:
        out[col] = _safe_float(df[col]) if col in df.columns else None
    for col in ["pts", "reb", "ast", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "oreb", "dreb", "tov", "stl", "blk", "pf", "pfd", "plus_minus"]:
        out[col] = _safe_int(df[col]) if col in df.columns else None
    out["payload"] = None
    for k, v in temporal(t, precision="retrospective").items():
        out[k] = v
    return out


def _normalize_injury(df: pd.DataFrame, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["game_id"] = df["game_id"].astype(str)
    out["player_id"] = df["player_id"].astype(str)
    out["team_id"] = df["team_id"].astype("string").where(df["team_id"].notna(), None)
    rt = pd.to_datetime(df["report_time"], utc=True, errors="coerce")
    out["report_time"] = rt
    out["record_id"] = [
        record_id("llimllib/injury_report", g, p, r.isoformat() if pd.notna(r) else "")
        for g, p, r in zip(out["game_id"], out["player_id"], rt)
    ]
    out["source_id"] = sid
    out["status"] = df["status"].astype(str)
    out["reason"] = df["reason"].where(df["reason"].notna(), None)
    out["detail"] = df["detail"].where(df["detail"].notna(), None)
    out["source_kind"] = "official_pdf_archive"
    out["payload"] = None
    out["event_time"] = rt
    out["valid_from"] = rt
    out["valid_to"] = None
    out["known_at"] = rt
    out["ingested_at"] = iso(t)
    out["knowledge_basis"] = "source_header_unverified"
    out["time_precision"] = "report_header"
    return out


def _normalize_rotations(df: pd.DataFrame, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["game_id"] = df["game_id"].astype(str)
    out["player_id"] = df["player_id"].astype(str)
    out["team_id"] = df["team_id"].astype(str)
    out["period"] = _safe_int(df["period"])
    out["clock_in_seconds"] = _safe_float(df["in_time"])
    out["clock_out_seconds"] = _safe_float(df["out_time"])
    out["matches_box_score"] = df["matches_box_score"].fillna(False).astype(bool)
    out["record_id"] = [
        record_id("llimllib/game_rotations", g, p, per, cin)
        for g, p, per, cin in zip(out["game_id"], out["player_id"], out["period"], out["clock_in_seconds"])
    ]
    out["source_id"] = sid
    out["payload"] = None
    for k, v in temporal(t, precision="game_clock_tenth").items():
        out[k] = v
    return out


def _normalize_player_status(df: pd.DataFrame, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["game_id"] = df["game_id"].astype(str)
    out["player_id"] = df["player_id"].astype(str)
    out["team_id"] = df["team_id"].astype("string").where(df["team_id"].notna(), None)
    out["starter"] = df["starter"]
    out["played"] = df["played"]
    out["status"] = df["status"].where(df["status"].notna(), None)
    out["reason"] = df["reason"].where(df["reason"].notna(), None)
    out["confirmed"] = False
    out["record_id"] = [record_id("llimllib/player_game_status", g, p) for g, p in zip(out["game_id"], out["player_id"])]
    out["source_id"] = sid
    out["payload"] = None
    for k, v in temporal(t, precision="retrospective").items():
        out[k] = v
    return out


def _normalize_betting_lines(df: pd.DataFrame, con, season: int, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    sched_rows = con.execute("SELECT game_id, game_date, scheduled_start FROM games WHERE season = ?", [season]).fetchall()
    date_map: dict[str, Any] = {}
    for gid, gdate, sstart in sched_rows:
        if gdate is not None:
            date_map[str(gid)] = gdate
        elif sstart is not None:
            date_map[str(gid)] = pd.Timestamp(sstart).tz_convert("America/New_York").date()

    frames = []
    for role in ("open", "close"):
        specs = [
            ("spreads", "home", f"{role}_spread", f"{role}_home_spread_odds", 1.0),
            ("spreads", "away", f"{role}_spread", f"{role}_away_spread_odds", -1.0),
            ("totals", "over", f"{role}_total", f"{role}_over_odds", 1.0),
            ("totals", "under", f"{role}_total", f"{role}_under_odds", 1.0),
            ("h2h", "home", None, f"{role}_home_moneyline", 1.0),
            ("h2h", "away", None, f"{role}_away_moneyline", 1.0),
        ]
        for market, selection, line_col, price_col, sign in specs:
            if price_col not in df.columns:
                continue
            sub = df[df[price_col].notna()].copy()
            if sub.empty:
                continue
            part = pd.DataFrame()
            part["game_id"] = sub["game_id"].astype(str)
            part["game_key"] = part["game_id"]
            part["game_date"] = part["game_id"].map(date_map)
            part["home_team"] = sub["home_team_id"].astype(str)
            part["away_team"] = sub["away_team_id"].astype(str)
            part["provider"] = sub["provider"].astype(str)
            part["market"] = market
            part["selection"] = selection
            part["price_role"] = role
            if line_col and line_col in sub.columns:
                part["line"] = pd.to_numeric(sub[line_col], errors="coerce") * sign
            else:
                part["line"] = None
            part["american_price"] = pd.to_numeric(sub[price_col], errors="coerce").round().astype("Int64")
            part["decimal_price"] = _american_to_decimal(sub[price_col])
            part["settlement"] = None
            part["record_id"] = [
                record_id("llimllib/betting_lines", gid, prov, role, market, selection)
                for gid, prov in zip(part["game_id"], part["provider"])
            ]
            part["source_id"] = sid
            part["payload"] = None
            part["event_time"] = None
            part["valid_from"] = pd.to_datetime(part["game_date"], utc=True, errors="coerce")
            part["valid_to"] = None
            part["known_at"] = None
            part["ingested_at"] = iso(t)
            part["knowledge_basis"] = "unknown_backfill"
            part["time_precision"] = "date_bucket"
            frames.append(part)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _normalize_openrapm(df: pd.DataFrame, season: int, sid: str, t) -> pd.DataFrame:
    if df.empty:
        return df
    out = pd.DataFrame()
    out["player_id"] = df["player_id"].astype(str)
    out["season"] = int(season)
    out["record_id"] = [record_id("llimllib/openrapm", season, p) for p in out["player_id"]]
    out["source_id"] = sid
    for col in ["possessions", "o_rating", "d_rating", "rating", "o_box_adj", "d_box_adj"]:
        out[col] = _safe_float(df[col]) if col in df.columns else None
    out["payload"] = None
    # Strictly quarantined as retrospective full-season RAPM; model only uses season-1 prior.
    for k, v in temporal(t, valid_from=f"{season}-07-01T00:00:00Z", precision="season_aggregate").items():
        out[k] = v
    return out


def fetch_catalog(seasons: list[int], datasets: list[str], refresh: bool = False) -> dict[str, int]:
    con = db()
    try:
        t = now()
        counts: dict[str, int] = {}
        meta_path, _ = download(CONFIG["llimllib_base"] + "/metadata.json", DATA / "raw" / "llimllib" / "metadata.json")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))["datasets"]

        # Ensure schedule is processed before betting_lines if both requested
        ordered = [d for d in ["schedule", "team_game_logs", "player_game_logs", "injury_report", "player_game_status", "game_rotations", "openrapm", "betting_lines"] if d in datasets]
        for d in datasets:
            if d not in ordered:
                ordered.append(d)

        for season in seasons:
            for name in ordered:
                info = metadata.get(name)
                if not info or season < info["first_season"] or season > info["last_season"]:
                    continue
                area = DATASETS[name]
                url = f"{CONFIG['llimllib_base']}/{area}/{name}/season={season}/data.parquet"
                path = DATA / "raw" / "llimllib" / area / name / f"season={season}" / "data.parquet"
                try:
                    if not path.exists() or refresh:
                        download(url, path)
                except Exception as exc:
                    print(f"[warn] {name} season={season} skipped: {exc}")
                    counts[f"{name}_errors"] = counts.get(f"{name}_errors", 0) + 1
                    continue
                schema_meta = pq.read_schema(path).metadata or {}
                source_updated = schema_meta.get(b"updated", b"").decode(errors="ignore")
                sid = provenance(
                    con,
                    source=f"llimllib/{name}",
                    url=url,
                    path=path,
                    ingested_at=t,
                    source_modified=source_updated,
                    license_note="Check upstream llimllib/nba_data & underlying NBA/ESPN terms.",
                    notes=f"Season {season}; natural-key idempotent upsert.",
                )
                df = pd.read_parquet(path)
                inserted = 0
                if name == "schedule":
                    inserted = insert_df(con, "games", _normalize_schedule(df, season, sid, t))
                elif name == "team_game_logs":
                    inserted = insert_df(con, "team_game_logs", _normalize_team_logs(df, season, sid, t))
                elif name == "player_game_logs":
                    inserted = insert_df(con, "player_game_logs", _normalize_player_logs(df, season, sid, t))
                elif name == "injury_report":
                    inserted = insert_df(con, "availability", _normalize_injury(df, sid, t))
                elif name == "game_rotations":
                    inserted = insert_df(con, "player_stints", _normalize_rotations(df, sid, t))
                elif name == "player_game_status":
                    inserted = insert_df(con, "lineup_observations", _normalize_player_status(df, sid, t))
                elif name == "betting_lines":
                    inserted = insert_df(con, "daily_odds", _normalize_betting_lines(df, con, season, sid, t))
                elif name == "openrapm":
                    inserted = insert_df(con, "openrapm", _normalize_openrapm(df, season, sid, t))
                counts[name] = counts.get(name, 0) + inserted
        return counts
    finally:
        con.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seasons", nargs="+", type=int, default=CONFIG["default_seasons"])
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=["schedule", "team_game_logs", "player_game_logs", "injury_report", "player_game_status", "betting_lines", "openrapm"],
    )
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    print(json.dumps(fetch_catalog(a.seasons, a.datasets, a.refresh), indent=2))


if __name__ == "__main__":
    main()
