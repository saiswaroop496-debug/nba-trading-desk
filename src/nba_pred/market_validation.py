"""Validate market_quotes table integrity, bookmaker coverage, and freshness."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "warehouse" / "nba.duckdb"


def validate_market_quotes(db_path: Path | None = None, days: int = 7) -> dict[str, Any]:
    """Check ``market_quotes`` table for completeness, bookmakers, and freshness."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB
    if not path.exists():
        return {"status": "error", "reason": "warehouse_not_found"}

    con = duckdb.connect(str(path), read_only=True)
    try:
        total = int(con.execute("SELECT COUNT(*) FROM market_quotes").fetchone()[0])
        by_book = con.execute(
            "SELECT bookmaker, COUNT(*) AS n FROM market_quotes GROUP BY bookmaker ORDER BY n DESC"
        ).fetchall()
        book_counts = {str(r[0]): int(r[1]) for r in by_book}

        cutoff = datetime.now(timezone.utc) - timedelta(days=int(days))
        fresh = int(
            con.execute("SELECT COUNT(*) FROM market_quotes WHERE known_at >= ?", [cutoff]).fetchone()[0]
        )
        games = int(con.execute("SELECT COUNT(DISTINCT game_id) FROM market_quotes").fetchone()[0])
        markets = con.execute(
            "SELECT market, COUNT(*) AS n FROM market_quotes GROUP BY market ORDER BY n DESC"
        ).fetchall()
        market_counts = {str(r[0]): int(r[1]) for r in markets}
    finally:
        con.close()

    return {
        "status": "ok" if total >= 1000 else "insufficient",
        "total_quotes": total,
        "by_bookmaker": book_counts,
        f"fresh_last_{int(days)}d": fresh,
        "games_covered": games,
        "market_types": market_counts,
        "has_pinnacle": book_counts.get("pinnacle", 0) > 0,
        "has_1xbet": book_counts.get("1xbet", 0) > 0,
    }
