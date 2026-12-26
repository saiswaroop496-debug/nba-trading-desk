"""Append-only structured JSONL context logger for paper bets."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "warehouse" / "nba.duckdb"
DEFAULT_SLATE = ROOT / "reports" / "upcoming_slate_predictions.json"
DEFAULT_LOG = ROOT / "reports" / "paper_bet_log.jsonl"


def log_paper_bet_with_context(
    game_id: str,
    market: str,
    selection: str,
    fair_prob: float,
    market_price: float,
    stake_usd: float,
    bookmaker: str = "unknown",
    *,
    db_path: Path | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append a paper bet with DuckDB game metadata and slate model predictions to JSONL."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB
    if not path.exists():
        return {"status": "error", "reason": "warehouse_not_found"}

    con = duckdb.connect(str(path), read_only=True)
    try:
        game_info = con.execute(
            "SELECT home_team_id, away_team_id, scheduled_start FROM games WHERE game_id = ?",
            [str(game_id)],
        ).fetchone()
    finally:
        con.close()

    if not game_info:
        return {"status": "error", "reason": "game_not_found"}

    slate_pred = None
    if DEFAULT_SLATE.exists():
        try:
            for row in json.loads(DEFAULT_SLATE.read_text(encoding="utf-8")):
                if str(row.get("game_id")) == str(game_id):
                    slate_pred = {
                        "meta_p_home": row.get("meta_p_home"),
                        "m1_mu_margin": row.get("m1_mu_margin"),
                        "m1_mu_total_reg": row.get("m1_mu_total_reg"),
                        "m1_p_ot": row.get("m1_p_ot"),
                        "anchor_status": row.get("anchor_status"),
                    }
                    break
        except Exception:
            slate_pred = None

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "game_id": str(game_id),
        "market": str(market),
        "selection": str(selection),
        "fair_prob": float(fair_prob),
        "market_price": float(market_price),
        "edge": round(float(fair_prob) - float(market_price), 5),
        "stake_usd": float(stake_usd),
        "bookmaker": str(bookmaker),
        "game_context": {
            "home_team_id": str(game_info[0]),
            "away_team_id": str(game_info[1]),
            "scheduled_start": str(game_info[2]),
        },
        "model_predictions": slate_pred,
    }

    target_log = Path(log_path) if log_path is not None else DEFAULT_LOG
    target_log.parent.mkdir(parents=True, exist_ok=True)
    with target_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    return {"status": "logged", "log_path": str(target_log), "log_entry": entry}
