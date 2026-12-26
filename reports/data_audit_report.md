# NBA Dataset Audit & Segregation Report (`wyattowalsh/basketball`)

**Source:** [wyattowalsh/basketball](https://www.kaggle.com/datasets/wyattowalsh/basketball/data) (Version 238, Kaggle timestamp `2026-06-29T21:57:51+00:00`)  
**Workspace:** `C:\Users\sai\.gemini\antigravity\scratch\nba-prediction-model`

---

## 1. Critical Audit Findings (Before Modeling)

### A. Data Freshness & Packaging Discrepancy (Version 238 Trap)
- Although Kaggle lists **Version 238** (`2026-06-29`) and `dataset-metadata.json` describes a **235-table star schema** (`dim_*`, `fact_*`, `agg_*`, `analytics_*`) with `2024-25` sample queries:
  - `run_summary.json` reports `"duration_seconds": 0.0` and `"rows_extracted": 0`.
  - `nba.duckdb` is **12,288 bytes (0 tables — completely empty)**.
  - The actual populated data inside `nba.sqlite` (2.35 GB) and the 16 `csv/*.csv` files **ends on `2023-06-12`** (end of the 2022–23 NBA Finals; `play_by_play` ends `2023-06-09`).
- **Implication for future NBA model:** This dataset is a clean historical foundation (**1946-11-01 to 2023-06-12**), NOT live 2024–2026 data. To predict current/upcoming NBA seasons, you will need to ingest `2023-24`, `2024-25`, `2025-26+` games via `nba_api` or `wyattowalsh/nbadb`.

### B. Missing 2012–13 Regular Season
- Across modern seasons (1980–2022), every Regular Season has ~943–1,230 games (plus normal lockout/COVID shortenings in 1998 [725], 2011 [990], 2019 [1,059], 2020 [1,080]).
- **Exception:** Season `2012` (`2012-13`) has **0 Regular Season games** in both `nba.sqlite` and `csv/game.csv` (only `Pre Season`: 116, `Playoffs`: 85, `All-Star`: 1).
- **Implication:** Rolling ELO, rest-day, or prior-season carry-over features must handle the `2011-12` -> `2013-14` gap explicitly instead of assuming continuous games.

### C. ~10% Satellite Table Dropout in Modern Seasons
- While `game.csv` has full Regular Season + Playoff schedules/box scores (e.g., all 1,230 Regular Season games in `2022-23`), ~10% of games in `2005–2022` are missing from `line_score`, `game_info`, `game_summary`, `officials`, `inactive_players`, and `play_by_play` (and ~15% missing from `other_stats`).
- Example: In `2022` Regular Season, 124 / 1,230 games (~10.1%) lack `line_score`.
- **Implication:** Always `LEFT JOIN` satellite tables onto `games_schedule` / `games_boxscore` and impute/flag missing values; never `INNER JOIN` on `line_score` or `other_stats` for game-level training.

### D. SQLite vs. CSV Dimension Divergence (Fixed in Segregation)
`nba.sqlite` and `csv/*.csv` match on all game/event tables, but **diverge on 6 dimension/draft tables**:
- `common_player_info`: `sqlite=3,632`, `csv=4,171` (`only_sqlite=512`, `only_csv=1,051`) -> **unioned to 4,836 players** in `dim_players`.
- `player`: `sqlite=4,815`, `csv=4,831` -> **unioned**.
- `draft_combine_stats`: `sqlite=1,633` (2000–2023), `csv=1,202` (2001–2023) -> SQLite is strict superset.
- `draft_history`: `sqlite=8,257`, `csv=7,990` -> SQLite is strict superset.
- `team_details` & `team_history`: `sqlite=27`, `csv=25` -> **unioned to 30 / 30 active teams** in `dim_teams`.
- `team_info_common`: **0 rows** in both SQLite and CSV (dropped).

### E. Duplicates & Anomalies (Cleaned in Segregation)
- `game.csv`: **56 duplicate `game_id` rows**, all caused by `"All Star"` vs `"All-Star"` label duplication. Zero duplicates in Regular Season or Playoffs.
- `wl_home` / `wl_away` nulls: **2 rows**, both shortened Pre Season games (`2007-10-19 BOS vs NJN`, `2008-10-11 PHX vs DEN`). Zero ties in Regular Season/Playoffs.
- `game_info` / `line_score`: 40 exact duplicate rows; `other_stats`: 10 exact dups; `officials`: 30 exact dups; `inactive_players`: 7 exact dups; `game_summary`: 40 exact dups + 54 extra broadcast rows; `play_by_play`: 7,360 duplicate `(game_id, eventnum)` rows.

### F. Era Coverage Cutoffs
- `1946–1995` (31,453 games): Basic box scores; pre-1979 lacks 3PT, OREB/DREB, STL, BLK, TOV; zero PBP/`other_stats`. Also includes 15 defunct franchises not in `team.csv`.
- `1996–2004` (10,812 games): `play_by_play` (~88–90%) and `other_stats` (~81–85%) begin in 1996; `officials` (~88–90%) begins in 2003.
- `2005–2022` (20,349 RS + 1,420 PO): Full modern feature coverage across box scores, `inactive_players` (~90%), `officials` (~90%), `line_score` (~90%), `other_stats` (~84%), and `play_by_play` (~90%); all 30 teams match `dim_teams` 100%.

---

## 2. Kaggle `/code` & `/discussion` Context
- **Browser inspection note:** Kaggle `/data` was inspected directly in the browser before a server restart; `/code` and `/discussion?sort=undefined` could not be opened in the browser after restart (`HUB_WINDOW_NOT_OPEN`), so notebook & discussion patterns were cross-checked via web search and verified against the local files:
  - Common community modeling patterns: XGBoost/LightGBM/Stacking game-winner classifiers using lagged rolling box scores (`FG_PCT`, `FG3_PCT`, `REB`, `AST`, `TOV`, rest days, home/away splits, ELO), player projection regressors, and SHAP explainability.
  - Common community caveats reported in discussions/nbadb docs (all confirmed directly in our audit above): historical pre-1980s null columns, missing PBP prior to 1996, API rate-limit dropouts (~10% missing satellite tables), duplicate rows, and SQLite/DuckDB sync gaps.

---

## 3. Segregated Data Layout (`data/segregated/`)

Total raw footprint (`5,141.5 MB`) was compacted and segregated into **`290.3 MB`** of ZSTD Parquet + `nba_model.duckdb`:

| Folder / File | DuckDB View | Rows | Purpose & Leakage Boundary |
|---|---|---:|---|
| `01_dimensions/teams.parquet` | `dim_teams` | 30 | All 30 franchises + arena/coach metadata (unioned SQLite+CSV) |
| `01_dimensions/team_history.parquet` | `dim_team_history` | 60 | Historical city/nickname spans |
| `01_dimensions/players.parquet` | `dim_players` | 4,836 | Master player bio/draft/position dimension (unioned SQLite+CSV) |
| `01_dimensions/draft_history.parquet` | `dim_draft_history` | 8,257 | Historical draft picks (1947–2023) |
| `01_dimensions/draft_combine_stats.parquet` | `dim_draft_combine_stats` | 1,633 | Combine measurements & drills (2000–2023) |
| `02_pregame_schedule/games_schedule.parquet` | `pregame_games_schedule` | 65,642 | **Leakage-safe** game calendar, teams, season_year, broadcaster |
| `02_pregame_schedule/officials.parquet` | `pregame_officials` | 70,941 | Referee crew assignments (23,575 games) |
| `02_pregame_schedule/inactive_players.parquet` | `pregame_inactive_players` | 110,184 | Inactive list / injury proxy (20,312 games) |
| `03_postgame_outcomes/games_boxscore.parquet` | `postgame_games_boxscore` | 65,642 | Deduped box scores + `home_win`, `home_margin`, `total_pts` |
| `03_postgame_outcomes/line_score.parquet` | `postgame_line_score` | 58,013 | Quarter & OT scoring |
| `03_postgame_outcomes/other_stats.parquet` | `postgame_other_stats` | 28,261 | Paint, 2nd-chance, fast-break, lead-change stats |
| `03_postgame_outcomes/game_info.parquet` | `postgame_game_info` | 58,013 | Attendance & game duration |
| `04_model_splits/modern_regular_season_2005_2022.parquet` | `split_modern_rs_2005_2022` | 20,349 | Primary modern training split (excludes 2012 RS gap) |
| `04_model_splits/modern_playoffs_2005_2022.parquet` | `split_modern_po_2005_2022` | 1,420 | Modern Playoff evaluation/holdout split |
| `04_model_splits/early_modern_1996_2004.parquet` | `split_early_modern_1996_2004` | 10,812 | Early PBP / `other_stats` era |
| `04_model_splits/historical_1946_1995.parquet` | `split_historical_1946_1995` | 31,453 | Pre-PBP historical games (ELO/baseline pretraining only) |
| `04_model_splits/exhibition_preseason_allstar.parquet` | `split_exhibition` | 1,608 | Pre Season & All-Star games (isolated from training) |
| `05_play_by_play/season_year=*/*.parquet` | `event_play_by_play` | 13,585,539 | Deduped PBP partitioned across 27 seasons (`277.5 MB` vs `2.15 GB` CSV) |
| `nba_model.duckdb` | *(all 18 views)* | — | Instant SQL access over all segregated Parquet files |
