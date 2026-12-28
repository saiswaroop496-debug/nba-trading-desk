"""Cloud daily refresh, gap self-improvement, RL MDP training, and static export pipeline.

Steps:
1. Refresh 2026-2027 schedule, box scores, rosters, injuries (`collectors.catalog`).
2. Rebuild derived travel/crosswalk tables (`collectors.build_derived`).
3. Collect live/pregame scoreboard, injuries, refs (`collectors.live_loop`).
4. If `ODDSPAPI_API_KEY` is configured, pull Pinnacle + 1xBet pre-match quotes (`collectors.oddspapi`).
5. Settle paper bets, 1xBet logs, and archived slate predictions.
6. Run daily gap-window Self-Improvement & RL Value Iteration trainer (`nba_pred.self_improve`).
7. Re-price upcoming slate (in IST + ET, with online calibration + RL timing advice).
8. Run `scripts/cross_book_diagnostic.py`, leakage monitor, and export static `docs/`.
"""
from __future__ import annotations

import argparse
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
from nba_pred.self_improve import run_self_improve_cycle
from scripts.cross_book_diagnostic import run_diagnostic
from scripts.export_static_desk import export_static


def run_daily(seasons: list[int] | None = None, sim_draws: int = 1200, trigger_retrain: bool = False) -> dict:
    seasons = seasons or [2026, 2027]
    summary: dict = {"seasons": seasons}

    summary["catalog"] = fetch_catalog(
        seasons,
        ["schedule", "team_game_logs", "player_game_logs", "injury_report", "player_game_status", "betting_lines", "openrapm"],
        refresh=True,
    )
    summary["derived"] = build_derived()

    ll = run_forward_cycle(include_exchange=False, include_refs=True)
    summary["live_loop"] = ll
    if ll.get("status") == "DEGRADED_HALT":
        raise RuntimeError(f"Forward collection DEGRADED_HALT: {ll.get('failures')}")

    if os.environ.get("ODDSPAPI_API_KEY"):
        try:
            from collectors.oddspapi import collect as collect_oddspapi

            summary["oddspapi"] = collect_oddspapi(days_ahead=2, bookmakers="1xbet,pinnacle", max_fixtures=20)
        except Exception as exc:
            summary["oddspapi_error"] = str(exc)
    else:
        summary["oddspapi"] = "skipped_missing_api_key"

    summary["paper_settlements"] = reconcile_paper_settlements()
    summary["onebet_settlements"] = reconcile_onebet_settlements()

    # Score upcoming slate FIRST so prediction_archive is always populated before self-improve cycle
    slate = score_upcoming_slate(min_season=2027, sim_draws=sim_draws)
    summary["priced_games"] = len(slate)

    try:
        si = run_self_improve_cycle(trigger_full_retrain=trigger_retrain)
        summary["self_improve"] = {
            "updated_at_ist": si.get("updated_at_ist"),
            "archive_settled": si.get("archive_settlement", {}).get("total_settled"),
            "archive_total": si.get("archive_settlement", {}).get("total_archived"),
            "rl_n_paths": si.get("rl_agent", {}).get("n_paths"),
            "rl_trained": si.get("rl_agent", {}).get("trained"),
            "cal_decision": si.get("online_calibrator", {}).get("decision"),
            "cal_oos_delta": si.get("online_calibrator", {}).get("oos_logloss_delta"),
        }
    except Exception as exc:
        summary["self_improve_error"] = str(exc)

    try:
        diag = run_diagnostic()
        summary["cross_book"] = {
            "n_matched": diag.get("n_matched_outcomes"),
            "n_clean_scored": diag.get("n_clean_scored"),
            "n_verified_candidates_ge_3pct": diag.get("n_verified_candidates_ge_3pct"),
        }
    except Exception as exc:
        summary["cross_book_error"] = str(exc)

    try:
        from scripts.props_vs_pinnacle_benchmark import run_benchmark as run_pvp_benchmark
        from scripts.totals_vs_pinnacle_benchmark import run_totals_benchmark

        pvp = run_pvp_benchmark()
        summary["props_vs_pinnacle"] = {
            "status": pvp.get("status"),
            "n_settled_quotes": pvp.get("n_settled_quotes"),
            "n_settled_games": pvp.get("n_settled_games"),
            "n_pending_quotes": pvp.get("n_pending_quotes"),
            "n_pending_games": pvp.get("n_pending_games"),
        }
        tvp = run_totals_benchmark()
        summary["totals_vs_pinnacle"] = {
            "status": tvp.get("status"),
            "n_settled_quotes": tvp.get("n_settled_quotes"),
            "n_settled_games": tvp.get("n_settled_games"),
            "n_pending_quotes": tvp.get("n_pending_quotes"),
            "n_pending_games": tvp.get("n_pending_games"),
        }
    except Exception as exc:
        summary["benchmarks_error"] = str(exc)

    mon = run_leakage_and_drift_monitors()
    leak_ok = bool(mon.get("leakage_scanner", {}).get("passed"))
    summary["leakage_passed"] = leak_ok
    if not leak_ok:
        raise RuntimeError(f"LEAKAGE_SCANNER_FAILED: {mon.get('leakage_scanner')}")
    summary["static_export"] = export_static()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="Attempt full walk-forward retrain if >=5 seasons exist in DB")
    ap.add_argument("--sim-draws", type=int, default=1200)
    args = ap.parse_args()
    print(json.dumps(run_daily(sim_draws=args.sim_draws, trigger_retrain=args.retrain), indent=2, default=str))
