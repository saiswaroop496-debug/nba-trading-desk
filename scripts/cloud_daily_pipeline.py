"""Cloud daily refresh pipeline (works in GitHub Actions with slim 2026-2027 DuckDB or locally).

Steps:
1. Refresh 2026-2027 schedule, box scores, rosters, injuries (`collectors.catalog`).
2. Rebuild derived travel/crosswalk tables (`collectors.build_derived`).
3. Collect live/pregame scoreboard, injuries, refs (`collectors.live_loop`).
4. If `ODDSPAPI_API_KEY` is configured, pull Pinnacle + 1xBet pre-match quotes (`collectors.oddspapi`).
5. Re-price upcoming slate using frozen `models/nba_desk_bundle.joblib` (`score_upcoming_slate`).
6. Run `scripts/cross_book_diagnostic.py`, reconcile settlements, run monitors, and export `docs/`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from collectors.build_derived import build as build_derived
from collectors.catalog import fetch_catalog
from collectors.live_loop import run_forward_cycle
from nba_pred.monitors import run_leakage_and_drift_monitors
from nba_pred.paper import reconcile_onebet_settlements, reconcile_paper_settlements
from nba_pred.pipeline import score_upcoming_slate
from scripts.cross_book_diagnostic import run_diagnostic
from scripts.export_static_desk import export_static


def run_daily(seasons: list[int] | None = None, sim_draws: int = 1200) -> dict:
    seasons = seasons or [2026, 2027]
    summary: dict = {"seasons": seasons}

    summary["catalog"] = fetch_catalog(
        seasons,
        ["schedule", "team_game_logs", "player_game_logs", "injury_report", "player_game_status", "betting_lines", "openrapm"],
        refresh=True,
    )
    summary["derived"] = build_derived()

    try:
        summary["live_loop"] = run_forward_cycle(include_exchange=False, include_refs=True)
    except Exception as exc:
        summary["live_loop_error"] = str(exc)

    if os.environ.get("ODDSPAPI_API_KEY"):
        try:
            from collectors.oddspapi import collect as collect_oddspapi

            summary["oddspapi"] = collect_oddspapi(days_ahead=2, bookmakers="1xbet,pinnacle", max_fixtures=20)
        except Exception as exc:
            summary["oddspapi_error"] = str(exc)
    else:
        summary["oddspapi"] = "skipped_missing_api_key"

    slate = score_upcoming_slate(min_season=2027, sim_draws=sim_draws)
    summary["priced_games"] = len(slate)

    try:
        diag = run_diagnostic()
        summary["cross_book"] = {
            "n_matched": diag.get("n_matched_outcomes"),
            "n_clean_scored": diag.get("n_clean_scored"),
            "n_verified_candidates_ge_3pct": diag.get("n_verified_candidates_ge_3pct"),
        }
    except Exception as exc:
        summary["cross_book_error"] = str(exc)

    summary["paper_settlements"] = reconcile_paper_settlements()
    summary["onebet_settlements"] = reconcile_onebet_settlements()
    mon = run_leakage_and_drift_monitors()
    summary["leakage_passed"] = mon.get("leakage_scanner", {}).get("passed")
    summary["static_export"] = export_static()
    return summary


if __name__ == "__main__":
    print(json.dumps(run_daily(), indent=2, default=str))
