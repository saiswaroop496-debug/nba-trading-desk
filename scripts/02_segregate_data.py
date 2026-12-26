"""Segregate raw NBA Kaggle dataset into clean, leakage-aware Parquet layers and a DuckDB warehouse."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CSV_DIR = RAW_DIR / "csv"
SQLITE_PATH = RAW_DIR / "nba.sqlite"
SEG_DIR = PROJECT_ROOT / "data" / "segregated"
REPORTS_DIR = PROJECT_ROOT / "reports"


def normalize_season_type(series: pd.Series) -> pd.Series:
    return series.replace({"All Star": "All-Star"})


def build_dimensions(out_dir: Path) -> dict[str, int]:
    """Union SQLite & CSV dimension tables, deduplicate, and write Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(SQLITE_PATH)
    counts: dict[str, int] = {}

    # 1. Teams + Team Details
    team_csv = pd.read_csv(CSV_DIR / "team.csv")
    td_sql = pd.read_sql('SELECT * FROM "team_details"', con)
    td_csv = pd.read_csv(CSV_DIR / "team_details.csv")
    td_sql["team_id"] = td_sql["team_id"].astype("int64")
    td_union = pd.concat([td_sql, td_csv], ignore_index=True).drop_duplicates(subset=["team_id"], keep="first")
    teams = team_csv.merge(
        td_union.drop(columns=[c for c in ["abbreviation", "nickname", "city", "yearfounded"] if c in td_union.columns]),
        left_on="id",
        right_on="team_id",
        how="left",
    ).drop(columns=["team_id"], errors="ignore")
    teams.to_parquet(out_dir / "teams.parquet", index=False)
    counts["teams"] = len(teams)

    # 2. Team History
    th_sql = pd.read_sql('SELECT * FROM "team_history"', con)
    th_csv = pd.read_csv(CSV_DIR / "team_history.csv")
    th_sql["team_id"] = th_sql["team_id"].astype("int64")
    th_union = pd.concat([th_sql, th_csv], ignore_index=True).drop_duplicates(
        subset=["team_id", "city", "nickname", "year_founded", "year_active_till"], keep="first"
    )
    th_union.to_parquet(out_dir / "team_history.parquet", index=False)
    counts["team_history"] = len(th_union)

    # 3. Players (union player + common_player_info from SQLite & CSV)
    p_sql = pd.read_sql('SELECT * FROM "player"', con)
    p_csv = pd.read_csv(CSV_DIR / "player.csv")
    p_sql["id"] = p_sql["id"].astype("int64")
    p_union = pd.concat([p_csv, p_sql], ignore_index=True).drop_duplicates(subset=["id"], keep="first")

    cpi_sql = pd.read_sql('SELECT * FROM "common_player_info"', con)
    cpi_csv = pd.read_csv(CSV_DIR / "common_player_info.csv", low_memory=False)
    cpi_sql["person_id"] = cpi_sql["person_id"].astype("int64")
    cpi_union = pd.concat([cpi_csv, cpi_sql], ignore_index=True).drop_duplicates(subset=["person_id"], keep="first")

    players = p_union.merge(
        cpi_union.drop(columns=[c for c in ["first_name", "last_name"] if c in cpi_union.columns]),
        left_on="id",
        right_on="person_id",
        how="outer",
    )
    players["player_id"] = players["id"].fillna(players["person_id"]).astype("int64")
    players = players.drop(columns=["id", "person_id"], errors="ignore").drop_duplicates(subset=["player_id"])
    # Cast mixed object cols cleanly
    for col in players.select_dtypes(include=["object"]).columns:
        players[col] = players[col].astype("string")
    players.to_parquet(out_dir / "players.parquet", index=False)
    counts["players"] = len(players)

    # 4. Draft History & Combine Stats (SQLite is strict superset of CSV)
    dh = pd.read_sql('SELECT * FROM "draft_history"', con)
    dh["person_id"] = dh["person_id"].astype("int64")
    dh["team_id"] = pd.to_numeric(dh["team_id"], errors="coerce").astype("Int64")
    for col in ["season", "round_number", "round_pick", "overall_pick", "player_profile_flag"]:
        dh[col] = pd.to_numeric(dh[col], errors="coerce").astype("Int64")
    dh.to_parquet(out_dir / "draft_history.parquet", index=False)
    counts["draft_history"] = len(dh)

    dc = pd.read_sql('SELECT * FROM "draft_combine_stats"', con)
    dc["player_id"] = pd.to_numeric(dc["player_id"], errors="coerce").astype("Int64")
    dc["season"] = pd.to_numeric(dc["season"], errors="coerce").astype("Int64")
    for col in dc.select_dtypes(include=["object"]).columns:
        dc[col] = dc[col].astype("string")
    dc.to_parquet(out_dir / "draft_combine_stats.parquet", index=False)
    counts["draft_combine_stats"] = len(dc)

    con.close()
    return counts


def build_pregame_and_outcomes() -> tuple[dict[str, int], pd.DataFrame]:
    """Segregate pre-game schedule/availability from post-game boxscores & satellite tables."""
    pre_dir = SEG_DIR / "02_pregame_schedule"
    post_dir = SEG_DIR / "03_postgame_outcomes"
    pre_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    # Deduplicate game.csv (All Star vs All-Star duplicates)
    g = pd.read_csv(CSV_DIR / "game.csv", low_memory=False)
    g["season_type"] = normalize_season_type(g["season_type"])
    g = g.drop_duplicates(subset=["game_id"], keep="first").copy()
    g["game_date"] = pd.to_datetime(g["game_date"], errors="coerce")
    g["season_year"] = g["season_id"].astype(str).str[-4:].astype("int64")
    g["home_win"] = pd.Series(pd.NA, index=g.index, dtype="Int8")
    valid_wl = g["wl_home"].isin(["W", "L"])
    g.loc[valid_wl, "home_win"] = (g.loc[valid_wl, "wl_home"] == "W").astype("Int8")
    g["home_margin"] = (g["pts_home"] - g["pts_away"]).astype("float64")
    g["total_pts"] = (g["pts_home"] + g["pts_away"]).astype("float64")
    g = g.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # Game summary (deduped on game_id, keeping primary broadcast row)
    gs = pd.read_csv(CSV_DIR / "game_summary.csv", low_memory=False).drop_duplicates(subset=["game_id"], keep="first")

    # Pre-game schedule (strictly zero post-game stats/scores)
    schedule_cols = [
        "game_id",
        "season_id",
        "season_year",
        "season_type",
        "game_date",
        "team_id_home",
        "team_abbreviation_home",
        "team_name_home",
        "team_id_away",
        "team_abbreviation_away",
        "team_name_away",
        "matchup_home",
    ]
    sched = g[schedule_cols].merge(
        gs[["game_id", "game_sequence", "gamecode", "natl_tv_broadcaster_abbreviation"]],
        on="game_id",
        how="left",
    )
    sched.to_parquet(pre_dir / "games_schedule.parquet", index=False)
    counts["games_schedule"] = len(sched)

    # Officials (pre-game crew assignments)
    off = pd.read_csv(CSV_DIR / "officials.csv", low_memory=False).drop_duplicates()
    off.to_parquet(pre_dir / "officials.parquet", index=False)
    counts["officials"] = len(off)

    # Inactive players (pre-game availability / injury proxy)
    inact = pd.read_csv(CSV_DIR / "inactive_players.csv", low_memory=False).drop_duplicates()
    inact.to_parquet(pre_dir / "inactive_players.parquet", index=False)
    counts["inactive_players"] = len(inact)

    # Post-game box scores
    g.to_parquet(post_dir / "games_boxscore.parquet", index=False)
    counts["games_boxscore"] = len(g)

    # Line score (quarter-by-quarter)
    ls = pd.read_csv(CSV_DIR / "line_score.csv", low_memory=False).drop_duplicates(subset=["game_id"], keep="first")
    ls["game_date_est"] = pd.to_datetime(ls["game_date_est"], errors="coerce")
    ls.to_parquet(post_dir / "line_score.parquet", index=False)
    counts["line_score"] = len(ls)

    # Other stats (paint, fast break, 2nd chance, etc.)
    os_df = pd.read_csv(CSV_DIR / "other_stats.csv", low_memory=False).drop_duplicates(subset=["game_id"], keep="first")
    os_df.to_parquet(post_dir / "other_stats.parquet", index=False)
    counts["other_stats"] = len(os_df)

    # Game info (attendance & duration - recorded post-game)
    gi = pd.read_csv(CSV_DIR / "game_info.csv", low_memory=False).drop_duplicates(subset=["game_id"], keep="first")
    gi["game_date"] = pd.to_datetime(gi["game_date"], errors="coerce")
    gi.to_parquet(post_dir / "game_info.parquet", index=False)
    counts["game_info"] = len(gi)

    return counts, g


def build_model_splits(g: pd.DataFrame) -> dict[str, int]:
    """Segregate games by competition type and data-coverage era."""
    splits_dir = SEG_DIR / "04_model_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    splits = {
        "modern_regular_season_2005_2022": g[
            (g["season_type"] == "Regular Season") & (g["season_year"] >= 2005)
        ],
        "modern_playoffs_2005_2022": g[
            (g["season_type"] == "Playoffs") & (g["season_year"] >= 2005)
        ],
        "early_modern_1996_2004": g[
            g["season_type"].isin(["Regular Season", "Playoffs"])
            & (g["season_year"] >= 1996)
            & (g["season_year"] <= 2004)
        ],
        "historical_1946_1995": g[
            g["season_type"].isin(["Regular Season", "Playoffs"])
            & (g["season_year"] < 1996)
        ],
        "exhibition_preseason_allstar": g[
            g["season_type"].isin(["Pre Season", "All-Star"])
        ],
    }

    for name, df in splits.items():
        df.to_parquet(splits_dir / f"{name}.parquet", index=False)
        counts[name] = len(df)
    return counts


def build_play_by_play_partitioned() -> dict[str, int]:
    """Stream 2.26 GB play_by_play.csv via DuckDB, deduplicate, enrich with season_year, and partition by season_year."""
    pbp_out = SEG_DIR / "05_play_by_play"
    pbp_out.mkdir(parents=True, exist_ok=True)

    pbp_csv = str(CSV_DIR / "play_by_play.csv").replace("\\", "/")
    games_pq = str(SEG_DIR / "02_pregame_schedule" / "games_schedule.parquet").replace("\\", "/")
    out_posix = str(pbp_out).replace("\\", "/")

    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false;")
    con.execute(
        f"""
        COPY (
            SELECT
                p.game_id::BIGINT AS game_id,
                g.season_year,
                g.season_type,
                p.eventnum,
                p.eventmsgtype,
                p.eventmsgactiontype,
                p.period,
                p.wctimestring,
                CAST(p.pctimestring AS VARCHAR) AS pctimestring,
                p.homedescription,
                p.neutraldescription,
                p.visitordescription,
                p.score,
                p.scoremargin,
                p.person1type,
                p.player1_id,
                p.player1_name,
                p.player1_team_id,
                p.player1_team_abbreviation,
                p.person2type,
                p.player2_id,
                p.player2_name,
                p.player2_team_id,
                p.player2_team_abbreviation,
                p.person3type,
                p.player3_id,
                p.player3_name,
                p.player3_team_id,
                p.player3_team_abbreviation,
                p.video_available_flag
            FROM (
                SELECT *,
                       ROW_NUMBER() OVER (PARTITION BY game_id, eventnum ORDER BY eventnum) AS _rn
                FROM read_csv_auto('{pbp_csv}', sample_size=50000)
            ) p
            JOIN read_parquet('{games_pq}') g
              ON p.game_id::BIGINT = g.game_id
            WHERE p._rn = 1
        ) TO '{out_posix}' (FORMAT PARQUET, PARTITION_BY (season_year), COMPRESSION ZSTD, OVERWRITE_OR_IGNORE 1);
        """
    )
    total_pbp = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_posix}/**/*.parquet', hive_partitioning=true)").fetchone()[0]
    partitions = con.execute(f"SELECT COUNT(DISTINCT season_year) FROM read_parquet('{out_posix}/**/*.parquet', hive_partitioning=true)").fetchone()[0]
    con.close()
    return {"play_by_play_rows": int(total_pbp), "season_partitions": int(partitions)}


def build_duckdb_warehouse() -> list[str]:
    """Create a curated DuckDB warehouse registering views over all segregated Parquet layers."""
    db_path = SEG_DIR / "nba_model.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))

    views = {
        "dim_teams": "01_dimensions/teams.parquet",
        "dim_team_history": "01_dimensions/team_history.parquet",
        "dim_players": "01_dimensions/players.parquet",
        "dim_draft_history": "01_dimensions/draft_history.parquet",
        "dim_draft_combine_stats": "01_dimensions/draft_combine_stats.parquet",
        "pregame_games_schedule": "02_pregame_schedule/games_schedule.parquet",
        "pregame_officials": "02_pregame_schedule/officials.parquet",
        "pregame_inactive_players": "02_pregame_schedule/inactive_players.parquet",
        "postgame_games_boxscore": "03_postgame_outcomes/games_boxscore.parquet",
        "postgame_line_score": "03_postgame_outcomes/line_score.parquet",
        "postgame_other_stats": "03_postgame_outcomes/other_stats.parquet",
        "postgame_game_info": "03_postgame_outcomes/game_info.parquet",
        "split_modern_rs_2005_2022": "04_model_splits/modern_regular_season_2005_2022.parquet",
        "split_modern_po_2005_2022": "04_model_splits/modern_playoffs_2005_2022.parquet",
        "split_early_modern_1996_2004": "04_model_splits/early_modern_1996_2004.parquet",
        "split_historical_1946_1995": "04_model_splits/historical_1946_1995.parquet",
        "split_exhibition": "04_model_splits/exhibition_preseason_allstar.parquet",
    }
    for view_name, rel_path in views.items():
        pq_path = str(SEG_DIR / rel_path).replace("\\", "/")
        con.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{pq_path}');")

    pbp_glob = str(SEG_DIR / "05_play_by_play" / "**" / "*.parquet").replace("\\", "/")
    con.execute(
        f"CREATE OR REPLACE VIEW event_play_by_play AS SELECT * FROM read_parquet('{pbp_glob}', hive_partitioning=true);"
    )
    created = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    con.close()
    return created


def main() -> None:
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Building segregated dimensions...")
    dim_counts = build_dimensions(SEG_DIR / "01_dimensions")

    print("2. Segregating pre-game schedule vs post-game outcomes...")
    game_counts, g_df = build_pregame_and_outcomes()

    print("3. Building era & competition-type model splits...")
    split_counts = build_model_splits(g_df)

    print("4. Partitioning play-by-play (2.26 GB CSV -> ZSTD Parquet by season_year)...")
    pbp_counts = build_play_by_play_partitioned()

    print("5. Creating DuckDB warehouse (nba_model.duckdb)...")
    views = build_duckdb_warehouse()

    summary = {
        "dimensions": dim_counts,
        "pregame_and_postgame": game_counts,
        "model_splits": split_counts,
        "play_by_play": pbp_counts,
        "duckdb_views": views,
    }
    out_summary = REPORTS_DIR / "segregation_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Segregation complete! Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
