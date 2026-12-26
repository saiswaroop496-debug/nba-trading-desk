"""Deep inspection of SQLite vs CSV differences, duplicate game_ids, and era coverage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    con_sql = sqlite3.connect(RAW_DIR / "nba.sqlite")

    diff_summary = {}
    for tbl in [
        "common_player_info",
        "draft_combine_stats",
        "draft_history",
        "player",
        "team_details",
        "team_history",
    ]:
        df_sql = pd.read_sql(f'SELECT * FROM "{tbl}"', con_sql)
        df_csv = pd.read_csv(RAW_DIR / "csv" / f"{tbl}.csv", low_memory=False)
        info = {"sqlite_rows": len(df_sql), "csv_rows": len(df_csv)}
        if "season" in df_sql.columns:
            info["sqlite_min_season"] = str(df_sql["season"].min())
            info["sqlite_max_season"] = str(df_sql["season"].max())
            info["csv_min_season"] = str(df_csv["season"].min())
            info["csv_max_season"] = str(df_csv["season"].max())
        key = "person_id" if "person_id" in df_sql.columns else ("id" if "id" in df_sql.columns else "team_id")
        if key in df_sql.columns and key in df_csv.columns:
            s_ids = set(df_sql[key].dropna())
            c_ids = set(df_csv[key].dropna())
            info["key"] = key
            info["only_sqlite_count"] = len(s_ids - c_ids)
            info["only_csv_count"] = len(c_ids - s_ids)
        diff_summary[tbl] = info
    con_sql.close()

    # Check game.csv duplicates and season_id anomalies
    g = pd.read_csv(RAW_DIR / "csv" / "game.csv", low_memory=False)
    g["game_date_dt"] = pd.to_datetime(g["game_date"], errors="coerce")
    g["season_year_derived"] = g["season_id"].astype(str).str[-4:].astype(int)
    g["season_prefix"] = g["season_id"].astype(str).str[:-4]

    dups = g[g.duplicated(subset=["game_id"], keep=False)].sort_values(["game_id", "game_date"])
    exact_dups = int(g.duplicated().sum())
    dup_id_diff_cols = []
    for gid, grp in dups.groupby("game_id"):
        varying = [c for c in g.columns if c not in ("game_date_dt",) and grp[c].nunique(dropna=False) > 1]
        dup_id_diff_cols.append({"game_id": int(gid), "rows": len(grp), "varying_cols": varying})

    # Check game_summary non-exact duplicates
    gs = pd.read_csv(RAW_DIR / "csv" / "game_summary.csv", low_memory=False)
    gs_no_exact = gs.drop_duplicates()
    gs_rem_dups = gs_no_exact[gs_no_exact.duplicated(subset=["game_id"], keep=False)]

    # Check wl_home nulls & pts_home == pts_away (ties?)
    wl_nulls = g[g["wl_home"].isna()][["game_id", "game_date", "season_type", "matchup_home", "pts_home", "pts_away", "wl_home", "wl_away"]]
    ties = g[g["pts_home"] == g["pts_away"]][["game_id", "game_date", "season_type", "matchup_home", "pts_home", "pts_away", "wl_home"]]

    # Check coverage by era (every 5 years + modern yearly)
    other_ids = set(pd.read_csv(RAW_DIR / "csv" / "other_stats.csv", usecols=["game_id"])["game_id"])
    inact_ids = set(pd.read_csv(RAW_DIR / "csv" / "inactive_players.csv", usecols=["game_id"])["game_id"])
    off_ids = set(pd.read_csv(RAW_DIR / "csv" / "officials.csv", usecols=["game_id"])["game_id"])
    ls_ids = set(pd.read_csv(RAW_DIR / "csv" / "line_score.csv", usecols=["game_id"])["game_id"])

    con_duck = duckdb.connect()
    pbp_path = str(RAW_DIR / "csv" / "play_by_play.csv").replace("\\", "/")
    pbp_ids = set(
        r[0]
        for r in con_duck.execute(
            f"SELECT DISTINCT CAST(game_id AS BIGINT) FROM read_csv_auto('{pbp_path}', sample_size=50000)"
        ).fetchall()
    )
    con_duck.close()

    g_dedup = g.drop_duplicates(subset=["game_id"]).copy()
    g_dedup["has_line_score"] = g_dedup["game_id"].isin(ls_ids)
    g_dedup["has_other_stats"] = g_dedup["game_id"].isin(other_ids)
    g_dedup["has_inactive"] = g_dedup["game_id"].isin(inact_ids)
    g_dedup["has_officials"] = g_dedup["game_id"].isin(off_ids)
    g_dedup["has_pbp"] = g_dedup["game_id"].isin(pbp_ids)
    g_dedup["has_fg3a"] = g_dedup["fg3a_home"].notna()
    g_dedup["has_tov"] = g_dedup["tov_home"].notna()
    g_dedup["has_oreb"] = g_dedup["oreb_home"].notna()

    # Coverage since 1995 by season_year_derived (Regular Season + Playoffs only)
    rs_po = g_dedup[g_dedup["season_type"].isin(["Regular Season", "Playoffs"])]
    cov_by_season = (
        rs_po[rs_po["season_year_derived"] >= 1990]
        .groupby("season_year_derived")
        .agg(
            games=("game_id", "count"),
            line_score=("has_line_score", "mean"),
            other_stats=("has_other_stats", "mean"),
            inactive=("has_inactive", "mean"),
            officials=("has_officials", "mean"),
            pbp=("has_pbp", "mean"),
            fg3a=("has_fg3a", "mean"),
            tov=("has_tov", "mean"),
        )
        .round(3)
        .reset_index()
        .to_dict(orient="records")
    )

    out = {
        "sqlite_vs_csv_diffs": diff_summary,
        "game_exact_dups": exact_dups,
        "game_dup_id_count": len(dup_id_diff_cols),
        "game_dup_id_season_types": dups["season_type"].value_counts().to_dict(),
        "game_dup_id_samples": dup_id_diff_cols[:10],
        "game_summary_non_exact_dups_count": len(gs_rem_dups),
        "game_summary_non_exact_dups_sample": gs_rem_dups.head(6).to_dict(orient="records"),
        "game_wl_nulls": wl_nulls.to_dict(orient="records"),
        "game_ties": ties.to_dict(orient="records"),
        "season_prefixes": g["season_prefix"].value_counts().to_dict(),
        "coverage_rs_po_since_1990": cov_by_season,
    }
    out_path = REPORTS_DIR / "deep_audit.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("Wrote", out_path)
    print("\nSQLite vs CSV diffs:")
    for k, v in diff_summary.items():
        print(" ", k, v)
    print("\ngame.csv dup_ids:", len(dup_id_diff_cols), "exact_dups:", exact_dups, "wl_nulls:", len(wl_nulls), "ties:", len(ties))
    print("\nCoverage (Regular Season + Playoffs, 1990+):")
    print(pd.DataFrame(cov_by_season).to_string(index=False))


if __name__ == "__main__":
    main()
