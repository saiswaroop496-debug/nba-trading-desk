"""Additive DuckDB logger for manual 1xBet decimal odds snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "warehouse" / "nba.duckdb"
DDL = """CREATE TABLE IF NOT EXISTS onebet_odds(
 record_id TEXT PRIMARY KEY, known_at TIMESTAMPTZ, match_text TEXT, game_id TEXT,
 market TEXT, selection TEXT, line DOUBLE, decimal_odds DOUBLE,
 model_fair_prob DOUBLE, ev_pct DOUBLE, decision TEXT, stake_inr INTEGER,
 source TEXT, settled BOOLEAN, result TEXT, settlement_rule TEXT)"""


def _con(db_path: Path | None = None):
    c = duckdb.connect(str(db_path or DB))
    c.execute(DDL)
    c.execute("ALTER TABLE onebet_odds ADD COLUMN IF NOT EXISTS settlement_rule TEXT")
    return c


def add(
    match: str,
    market: str,
    selection: str,
    odds: float,
    line: float | None = None,
    fair: float | None = None,
    game_id: str | None = None,
    bankroll: float = 1000.0,
    db_path: Path | None = None,
) -> dict:
    from nba_pred.onebet_market_rules import assert_rule_known
    from nba_pred.value_bet import value_bet

    settlement_rule = assert_rule_known(market)  # raises on unknown -> no bet logged
    vb = (
        value_bet(fair, odds, bankroll)
        if fair is not None
        else {"ev_pct": None, "decision": "NO_FAIR", "stake_inr": 0}
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    if game_id is None:
        try:
            from nba_pred.paper import _resolve_onebet_game_id

            game_id = _resolve_onebet_game_id(match, now_iso, db_path)
        except Exception:
            game_id = None
    rid = hashlib.sha1(f"{match}|{market}|{selection}|{line}|{now_iso}".encode()).hexdigest()[:16]
    c = _con(db_path)
    try:
        c.execute(
            """INSERT OR REPLACE INTO onebet_odds (
                record_id, known_at, match_text, game_id, market, selection, line,
                decimal_odds, model_fair_prob, ev_pct, decision, stake_inr,
                source, settled, result, settlement_rule
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                rid,
                now_iso,
                match,
                game_id,
                market,
                selection,
                line,
                odds,
                fair,
                vb["ev_pct"],
                vb["decision"],
                vb["stake_inr"],
                "1xbet_manual",
                False,
                None,
                settlement_rule,
            ],
        )
    finally:
        c.close()
    return {"record_id": rid, "settlement_rule": settlement_rule, **vb}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--market", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--odds", type=float, required=True)
    ap.add_argument("--line", type=float)
    ap.add_argument("--fair", type=float)
    ap.add_argument("--bankroll", type=float, default=1000.0)
    a = ap.parse_args()
    print(
        json.dumps(
            add(a.match, a.market, a.selection, a.odds, a.line, a.fair, bankroll=a.bankroll),
            indent=2,
        )
    )
