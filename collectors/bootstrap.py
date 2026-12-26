"""One-shot free-source warehouse bootstrap & backfill across modern seasons (2019-2027)."""
from __future__ import annotations

import argparse
import json

from collectors.audit import audit
from collectors.build_derived import build
from collectors.catalog import CONFIG, fetch_catalog
from collectors.kaggle_odds import import_kaggle
from collectors.pbp_archive import run as pbp_run
from collectors.referees import collect as collect_refs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seasons", nargs="+", type=int, default=CONFIG["default_seasons"])
    p.add_argument("--rotation-seasons", nargs="+", type=int, default=CONFIG["rotation_seasons"])
    p.add_argument("--pbp-seasons", nargs="+", type=int, default=[2025])
    p.add_argument("--all-pbp-games", action="store_true")
    p.add_argument("--skip-refs", action="store_true")
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()

    out = {}
    out["catalog_core"] = fetch_catalog(
        a.seasons,
        ["schedule", "team_game_logs", "player_game_logs", "injury_report", "player_game_status", "betting_lines", "openrapm"],
        refresh=a.refresh,
    )
    out["catalog_rotations"] = fetch_catalog(a.rotation_seasons, ["game_rotations"], refresh=a.refresh)
    out["kaggle_rows"] = import_kaggle(refresh=a.refresh)
    if not a.skip_refs:
        try:
            out["referees"] = collect_refs()
        except Exception as exc:
            out["referees_error"] = str(exc)
    out["derived"] = build()
    out["pbp"] = pbp_run(a.pbp_seasons, games=None, all_games=a.all_pbp_games, refresh=a.refresh)
    # Re-run derived crosswalks/audit after PBP if needed
    out["audit"] = audit()["quality_checks"]
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
