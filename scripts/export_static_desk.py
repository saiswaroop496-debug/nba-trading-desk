"""Export a self-contained static Trading Desk bundle into ``docs/`` for GitHub Pages / Cloudflare Pages."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nba_pred.server import (
    _load_slate_rows,
    api_cross_book,
    api_execution_status,
    api_gate7b_real,
    api_ledger,
    api_live_games,
    api_market_validation,
    api_onebet_odds,
    api_ops_status,
    api_players,
    api_self_improve,
    api_summary,
    api_teams,
)

DOCS_DIR = ROOT / "docs"
DATA_DIR = DOCS_DIR / "data"
DESK_HTML = ROOT / "src" / "nba_pred" / "desk.html"


def _offline_schedule_verify() -> dict:
    """Build honest schedule snapshot without fabricating live ESPN verification."""
    rows = _load_slate_rows()
    dates = sorted({str(r.get("game_date", ""))[:10] for r in rows if r.get("game_date")})[:2]
    checks = []
    for d in dates:
        day_games = [r for r in rows if str(r.get("game_date", ""))[:10] == d]
        checks.append(
            {
                "et_date": d,
                "db_count": len(day_games),
                "espn_count": None,
                "matched_count": len(day_games),
                "exact_match": False,
                "espn_error": "offline_static_snapshot",
                "games": [
                    {
                        "game_id": str(g["game_id"]),
                        "away": f"{g.get('away_name')} ({g.get('away_abbr')})",
                        "home": f"{g.get('home_name')} ({g.get('home_abbr')})",
                        "scheduled_start": str(g.get("scheduled_start")),
                    }
                    for g in day_games
                ],
            }
        )
    return {
        "espn_checked": False,
        "all_matched": False,
        "source": "offline_static_snapshot",
        "et_today": dates[0] if dates else datetime.now(timezone.utc).date().isoformat(),
        "dates": checks,
    }


def export_static(out_dir: Path = DOCS_DIR) -> dict:
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    sync_ts = now_utc.strftime("%Y-%m-%d %H:%M UTC")
    sync_ts_ist = now_utc.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %I:%M %p IST")

    payloads = {
        "summary.json": api_summary(),
        "slate.json": _load_slate_rows(),
        "ledger.json": api_ledger(),
        "live-games.json": api_live_games(limit=30),
        "schedule-verify.json": _offline_schedule_verify(),
        "teams.json": api_teams(),
        "players.json": [
            p for p in api_players(team_id=None, q=None, min_season=2026, limit=1000)
            if p.get("team_abbr")
        ],
        "ops-status.json": api_ops_status(),
        "execution-status.json": api_execution_status(),
        "cross-book.json": api_cross_book(),
        "market-validation.json": api_market_validation(),
        "onebet-odds.json": api_onebet_odds(limit=100),
        "gate7b-real.json": api_gate7b_real(),
        "self-improve.json": api_self_improve(),
    }

    # Stamp snapshot_taken_at and preserve non-empty committed local ledger / 1xBet logs in CI
    for fname, count_key in (("ledger.json", "total_bets"), ("onebet-odds.json", "total")):
        existing_path = data_dir / fname
        new_obj = payloads.get(fname)
        if isinstance(new_obj, dict) and int(new_obj.get(count_key) or 0) > 0:
            new_obj["snapshot_taken_at"] = sync_ts_ist
            new_obj["snapshot_taken_at_utc"] = sync_ts
        elif existing_path.exists() and isinstance(new_obj, dict) and int(new_obj.get(count_key) or 0) == 0:
            try:
                old_obj = json.loads(existing_path.read_text(encoding="utf-8"))
                if isinstance(old_obj, dict) and int(old_obj.get(count_key) or 0) > 0:
                    payloads[fname] = old_obj
            except Exception:
                pass

    # Keep execution-status.json aligned with preserved committed ledger when CI cache lacks local orders/fills
    led = payloads.get("ledger.json")
    exe = payloads.get("execution-status.json")
    if isinstance(led, dict) and isinstance(exe, dict) and int(exe.get("settled_bets") or 0) == 0 and int(led.get("settled_bets") or 0) > 0:
        exe["settled_bets"] = int(led.get("settled_bets") or 0)
        exe["ledger_source"] = "preserved_committed_ledger"

    pvp_path = ROOT / "reports" / "props_vs_pinnacle.json"
    if pvp_path.exists():
        try:
            payloads["props-vs-pinnacle.json"] = json.loads(pvp_path.read_text(encoding="utf-8"))
        except Exception as exc:
            payloads["props-vs-pinnacle.json"] = {"error": f"props_vs_pinnacle_error:{exc}"}
    else:
        payloads["props-vs-pinnacle.json"] = {"error": "props_vs_pinnacle_missing"}

    tvp_path = ROOT / "reports" / "totals_vs_pinnacle.json"
    if tvp_path.exists():
        try:
            payloads["totals-vs-pinnacle.json"] = json.loads(tvp_path.read_text(encoding="utf-8"))
        except Exception as exc:
            payloads["totals-vs-pinnacle.json"] = {"error": f"totals_vs_pinnacle_error:{exc}"}
    else:
        payloads["totals-vs-pinnacle.json"] = {"error": "totals_vs_pinnacle_missing"}

    written = {}
    for fname, obj in payloads.items():
        p = data_dir / fname
        p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
        written[fname] = p.stat().st_size

    html = DESK_HTML.read_text(encoding="utf-8")
    boot_flag = (
        "<script>\n"
        "window.STATIC_CLOUD_MODE = true;\n"
        f"window.STATIC_SYNC_TIME = {json.dumps(sync_ts)};\n"
        f"window.STATIC_SYNC_TIME_IST = {json.dumps(sync_ts_ist)};\n"
        "</script>\n"
    )
    marker = "<script>\nconst STATE ="
    if marker not in html:
        raise RuntimeError(f"Expected static boot injection marker not found in {DESK_HTML}")
    html = html.replace(marker, boot_flag + marker, 1)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    return {"out_dir": str(out_dir), "sync_time": sync_ts, "sync_time_ist": sync_ts_ist, "files": len(written) + 2}


if __name__ == "__main__":
    print(json.dumps(export_static(), indent=2))
