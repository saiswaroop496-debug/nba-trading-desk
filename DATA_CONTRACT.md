# Data contract

## Temporal columns (every data table)

| Column | Meaning |
|---|---|
| `event_time` | When the real-world event occurred, if known. NULL for retrospective summaries. |
| `valid_from` / `valid_to` | Business validity interval. |
| `known_at` | Earliest defensible time the information was available to a bettor. NULL = unknown / quarantined. |
| `ingested_at` | When this repo observed/downloaded the record. Never use as historical knowledge time. |
| `knowledge_basis` | `source_header_unverified`, `source_timestamp`, `collector`, `schedule_derived`, `reconstructed_game_clock`, `unknown_backfill`. |
| `time_precision` | `report_header`, `api_last_update_or_observation`, `exchange_snapshot`, `cdn_snapshot`, `game_clock_tenth`, `scheduled`, `retrospective`. |

## Hard rules

1. **ASOF joins use `known_at <= decision_time`.** Never join on `ingested_at` for historical backfills.
2. **NULL is unknown.** Never coerce missing limits, defender distance, or prices to zero.
3. **Retrospective tables are quarantined.** `team_game_logs`, `player_game_logs`, `daily_odds`, `openrapm`, `player_stints`, `lineup_intervals`, `possessions`, `shots`, and `lineup_observations` (when `confirmed=FALSE`) have `known_at=NULL`. They are labels / ex-post history lagged strictly prior to `game_date`.
4. **Injury archive timestamps are nominal (`source_header_unverified`).**
5. **Missing injury row != healthy.**
6. **Natural-key `record_id`:** Upserts never hash `source_id` (file hash) or current wall time into `record_id`, preventing duplicate rows on upstream refreshes.
