# NBA Prediction Model — Data Workspace

Downloaded, audited, and segregated from Kaggle [`wyattowalsh/basketball`](https://www.kaggle.com/datasets/wyattowalsh/basketball) (Version 238).

## Directory Structure
- `data/raw/` — Original `basketball.zip`, `nba.sqlite`, `nba.duckdb` (empty upstream), and 16 raw CSVs.
- `data/segregated/` — Clean, deduplicated, leakage-segregated Parquet files (`290.3 MB` total) + `nba_model.duckdb`.
  - `01_dimensions/` — Conformed team, player, and draft dimensions (unioned SQLite + CSV).
  - `02_pregame_schedule/` — Leakage-safe schedule, officials, and inactive players.
  - `03_postgame_outcomes/` — Targets and box scores (`games_boxscore`, `line_score`, `other_stats`, `game_info`). **Must be lagged prior to `game_date` before modeling.**
  - `04_model_splits/` — Competition & era splits (`modern_regular_season_2005_2022`, `modern_playoffs_2005_2022`, `early_modern_1996_2004`, `historical_1946_1995`, `exhibition_preseason_allstar`).
  - `05_play_by_play/` — 13.59M event rows partitioned by `season_year` (ZSTD Parquet).
- `scripts/`
  - `01_audit_raw_data.py` — Zip CRC verification, SQLite/DuckDB/CSV profiling, cross-table checks.
  - `01b_deep_audit.py` — SQLite vs. CSV discrepancies, duplicate diagnostics, seasonal coverage.
  - `01c_parity_check.py` — Key overlap & franchise continuity verification.
  - `02_segregate_data.py` — Builds all segregated Parquet layers and `nba_model.duckdb`.
- `reports/`
  - `data_audit_report.md` — Full audit findings, caveats, and segregated schema map.
  - `audit_summary.json`, `deep_audit.json`, `segregation_summary.json` — Machine-readable audit artifacts.

## Quick Query Example
```python
import duckdb

con = duckdb.connect("data/segregated/nba_model.duckdb", read_only=True)
df = con.sql("""
    SELECT season_year, COUNT(*) AS games, AVG(home_win) AS home_win_rate
    FROM split_modern_rs_2005_2022
    GROUP BY season_year
    ORDER BY season_year
""").df()
print(df)
```
