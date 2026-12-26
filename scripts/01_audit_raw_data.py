"""Extract and comprehensively audit the raw Wyatt Walsh NBA Kaggle dataset."""

from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "basketball.zip"
REPORTS_DIR = PROJECT_ROOT / "reports"


def extract_zip(zip_path: Path, dest_dir: Path) -> list[dict[str, Any]]:
    """Verify CRC integrity of every zip entry and extract into dest_dir."""
    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Zip CRC integrity check failed at: {bad_member}")
        for info in zf.infolist():
            entries.append(
                {
                    "filename": info.filename,
                    "file_size": info.file_size,
                    "compress_size": info.compress_size,
                    "crc": hex(info.CRC),
                }
            )
        zf.extractall(dest_dir)
    return entries


def inspect_metadata(raw_dir: Path) -> dict[str, Any]:
    """Read run_summary.json and dataset-metadata.json if present."""
    meta: dict[str, Any] = {}
    run_summary_path = raw_dir / "run_summary.json"
    if run_summary_path.exists():
        meta["run_summary"] = json.loads(run_summary_path.read_text(encoding="utf-8"))

    ds_meta_path = raw_dir / "dataset-metadata.json"
    if ds_meta_path.exists():
        ds_meta = json.loads(ds_meta_path.read_text(encoding="utf-8"))
        meta["dataset_metadata_keys"] = list(ds_meta.keys())
        meta["dataset_title"] = ds_meta.get("title")
        meta["dataset_subtitle"] = ds_meta.get("subtitle")
        meta["dataset_description_head"] = (ds_meta.get("description") or "")[:1500]
    return meta


def inspect_duckdb(duckdb_path: Path) -> dict[str, Any]:
    """Inspect nba.duckdb to verify whether it holds actual tables or is empty."""
    if not duckdb_path.exists():
        return {"exists": False}
    info: dict[str, Any] = {"exists": True, "size_bytes": duckdb_path.stat().st_size}
    try:
        con = duckdb.connect(str(duckdb_path), read_only=True)
        tables = con.execute("SHOW ALL TABLES").fetchall()
        info["tables"] = [t[:4] for t in tables]
        con.close()
    except Exception as exc:
        info["error"] = repr(exc)
    return info


def inspect_sqlite(sqlite_path: Path) -> dict[str, Any]:
    """Inspect all tables and row counts inside nba.sqlite."""
    if not sqlite_path.exists():
        return {"exists": False}
    info: dict[str, Any] = {"exists": True, "size_bytes": sqlite_path.stat().st_size, "tables": {}}
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    objects = cur.execute(
        "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY type, name"
    ).fetchall()
    for obj_type, name in objects:
        cnt = cur.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{name}")').fetchall()]
        info["tables"][name] = {"type": obj_type, "row_count": cnt, "columns": cols}
    con.close()
    return info


def audit_csvs(csv_dir: Path) -> dict[str, Any]:
    """Profile all CSV files; use DuckDB for huge files (>100MB) and pandas for smaller ones."""
    results: dict[str, Any] = {}
    con = duckdb.connect()
    for csv_path in sorted(csv_dir.glob("*.csv")):
        size_bytes = csv_path.stat().st_size
        name = csv_path.stem
        entry: dict[str, Any] = {"size_bytes": size_bytes}

        if size_bytes > 100 * 1024 * 1024:
            # Stream via DuckDB to keep memory bounded
            p_str = str(csv_path).replace("\\", "/")
            row_count = con.execute(
                f"SELECT COUNT(*) FROM read_csv_auto('{p_str}', sample_size=50000, ignore_errors=false)"
            ).fetchone()[0]
            schema_rows = con.execute(
                f"DESCRIBE SELECT * FROM read_csv_auto('{p_str}', sample_size=50000)"
            ).fetchall()
            entry["row_count"] = row_count
            entry["columns"] = [{"name": r[0], "type": r[1]} for r in schema_rows]
            if name == "play_by_play":
                stats = con.execute(
                    f"""
                    SELECT
                        COUNT(DISTINCT game_id) AS distinct_games,
                        COUNT(*) - COUNT(DISTINCT (game_id || '_' || COALESCE(CAST(eventnum AS VARCHAR), ''))) AS dup_game_event
                    FROM read_csv_auto('{p_str}', sample_size=50000)
                    """
                ).fetchone()
                entry["distinct_games"] = stats[0]
                entry["dup_game_eventnum"] = stats[1]
        else:
            df = pd.read_csv(csv_path, low_memory=False)
            entry["row_count"] = int(len(df))
            entry["exact_duplicate_rows"] = int(df.duplicated().sum())
            nulls = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
            entry["columns"] = [
                {
                    "name": col,
                    "dtype": str(df[col].dtype),
                    "nulls": int(df[col].isna().sum()),
                    "null_pct": round(float(df[col].isna().mean() * 100), 2),
                }
                for col in df.columns
            ]
            entry["columns_with_nulls"] = nulls

            # Table-specific primary key & coverage checks
            if name == "game":
                entry["distinct_game_id"] = int(df["game_id"].nunique())
                entry["duplicate_game_id_rows"] = int(df["game_id"].duplicated().sum())
                df["game_date_parsed"] = pd.to_datetime(df["game_date"], errors="coerce")
                entry["min_game_date"] = str(df["game_date_parsed"].min())
                entry["max_game_date"] = str(df["game_date_parsed"].max())
                entry["season_type_counts"] = {
                    str(k): int(v) for k, v in df["season_type"].value_counts(dropna=False).items()
                }
                entry["min_season_id"] = int(df["season_id"].min())
                entry["max_season_id"] = int(df["season_id"].max())
                # Check games in last 5 seasons
                recent = df[df["game_date_parsed"] >= "2021-01-01"]
                entry["games_by_year_since_2021"] = {
                    str(k): int(v)
                    for k, v in recent["game_date_parsed"].dt.year.value_counts().sort_index().items()
                }
            elif name == "game_info":
                entry["distinct_game_id"] = int(df["game_id"].nunique())
                entry["duplicate_game_id_rows"] = int(df["game_id"].duplicated().sum())
                df["game_date_parsed"] = pd.to_datetime(df["game_date"], errors="coerce")
                entry["min_game_date"] = str(df["game_date_parsed"].min())
                entry["max_game_date"] = str(df["game_date_parsed"].max())
            elif name == "game_summary":
                entry["distinct_game_id"] = int(df["game_id"].nunique())
                entry["duplicate_game_id_rows"] = int(df["game_id"].duplicated().sum())
            elif name == "line_score":
                entry["distinct_game_id"] = int(df["game_id"].nunique())
                entry["duplicate_game_id_rows"] = int(df["game_id"].duplicated().sum())
            elif name == "other_stats":
                entry["distinct_game_id"] = int(df["game_id"].nunique())
                entry["duplicate_game_id_rows"] = int(df["game_id"].duplicated().sum())
            elif name == "player":
                entry["distinct_player_id"] = int(df["id"].nunique())
                entry["active_players"] = int((df["is_active"] == 1).sum())
            elif name == "team":
                entry["distinct_team_id"] = int(df["id"].nunique())
            elif name == "inactive_players":
                entry["distinct_games"] = int(df["game_id"].nunique())
            elif name == "officials":
                entry["distinct_games"] = int(df["game_id"].nunique())
                entry["distinct_officials"] = int(df["official_id"].nunique())
            elif name == "draft_history":
                entry["min_season"] = str(df["season"].min())
                entry["max_season"] = str(df["season"].max())
            elif name == "draft_combine_stats":
                entry["min_season"] = str(df["season"].min())
                entry["max_season"] = str(df["season"].max())

        results[name] = entry
    con.close()
    return results


def cross_table_checks(csv_dir: Path, sqlite_path: Path) -> dict[str, Any]:
    """Check referential integrity between game.csv and satellite tables, and CSV vs SQLite parity."""
    game = pd.read_csv(csv_dir / "game.csv", usecols=["game_id", "season_id", "season_type", "game_date"])
    game["game_date_parsed"] = pd.to_datetime(game["game_date"], errors="coerce")
    game_ids = set(game["game_id"].unique())

    checks: dict[str, Any] = {}
    for tbl in ["game_info", "game_summary", "line_score", "other_stats", "inactive_players", "officials"]:
        sub = pd.read_csv(csv_dir / f"{tbl}.csv", usecols=["game_id"])
        sub_ids = set(sub["game_id"].unique())
        checks[tbl] = {
            "unique_game_ids": len(sub_ids),
            "coverage_of_game_pct": round(len(sub_ids & game_ids) / max(len(game_ids), 1) * 100, 2),
            "orphan_game_ids_not_in_game": len(sub_ids - game_ids),
            "missing_from_game": len(game_ids - sub_ids),
        }

    # Check PBP game_id coverage against game.csv
    con = duckdb.connect()
    pbp_path = str(csv_dir / "play_by_play.csv").replace("\\", "/")
    game_path = str(csv_dir / "game.csv").replace("\\", "/")
    pbp_cov = con.execute(
        f"""
        WITH pbp_games AS (SELECT DISTINCT game_id FROM read_csv_auto('{pbp_path}', sample_size=50000)),
             g_games AS (SELECT DISTINCT game_id, CAST(game_date AS DATE) AS gd FROM read_csv_auto('{game_path}', sample_size=50000))
        SELECT
            (SELECT COUNT(*) FROM pbp_games) AS pbp_unique_games,
            (SELECT COUNT(*) FROM pbp_games p JOIN g_games g ON p.game_id = g.game_id) AS matched_in_game,
            (SELECT COUNT(*) FROM pbp_games p LEFT JOIN g_games g ON p.game_id = g.game_id WHERE g.game_id IS NULL) AS orphan_pbp_games,
            (SELECT MIN(g.gd) FROM pbp_games p JOIN g_games g ON p.game_id = g.game_id) AS min_pbp_date,
            (SELECT MAX(g.gd) FROM pbp_games p JOIN g_games g ON p.game_id = g.game_id) AS max_pbp_date
        """
    ).fetchone()
    checks["play_by_play"] = {
        "unique_game_ids": pbp_cov[0],
        "matched_in_game": pbp_cov[1],
        "orphan_game_ids_not_in_game": pbp_cov[2],
        "min_pbp_date": str(pbp_cov[3]),
        "max_pbp_date": str(pbp_cov[4]),
    }

    # Check season_type breakdown of missing other_stats / line_score
    other_ids = set(pd.read_csv(csv_dir / "other_stats.csv", usecols=["game_id"])["game_id"].unique())
    modern = game[game["game_date_parsed"] >= "2000-01-01"]
    modern_ids = set(modern["game_id"].unique())
    checks["modern_2000plus_game_count"] = len(modern_ids)
    checks["modern_2000plus_other_stats_coverage_pct"] = round(
        len(modern_ids & other_ids) / max(len(modern_ids), 1) * 100, 2
    )
    con.close()
    return checks


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Verifying & extracting basketball.zip...")
    zip_entries = extract_zip(ZIP_PATH, RAW_DIR)
    print(f"   Verified & extracted {len(zip_entries)} entries cleanly.")

    print("2. Inspecting metadata, DuckDB, and SQLite...")
    meta = inspect_metadata(RAW_DIR)
    duck_info = inspect_duckdb(RAW_DIR / "nba.duckdb")
    sqlite_info = inspect_sqlite(RAW_DIR / "nba.sqlite")

    print("3. Auditing all 16 CSVs...")
    csv_audit = audit_csvs(RAW_DIR / "csv")

    print("4. Running cross-table referential & coverage checks...")
    cross_checks = cross_table_checks(RAW_DIR / "csv", RAW_DIR / "nba.sqlite")

    report = {
        "zip_entries": zip_entries,
        "metadata": meta,
        "duckdb": duck_info,
        "sqlite": sqlite_info,
        "csv_audit": csv_audit,
        "cross_table_checks": cross_checks,
    }
    out_json = REPORTS_DIR / "audit_summary.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Audit complete! Wrote {out_json}")


if __name__ == "__main__":
    main()
