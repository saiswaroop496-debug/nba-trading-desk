"""Import execution telemetry (orders/fills) from JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nba_lab.core import db, insert

REQUIRED = {
    "orders": [
        "record_id", "source_id", "client_order_id", "bookmaker", "market", "selection",
        "requested_decimal_price", "quoted_decimal_price", "quote_observed_at",
        "requested_stake", "currency", "sent_at", "status", "is_paper",
        "event_time", "valid_from", "known_at", "ingested_at", "knowledge_basis", "time_precision",
    ],
    "fills": [
        "record_id", "source_id", "client_order_id", "provider_fill_id",
        "filled_stake", "fill_decimal_price", "filled_at", "is_paper",
        "event_time", "valid_from", "known_at", "ingested_at", "knowledge_basis", "time_precision",
    ],
}


def import_jsonl(path: Path) -> dict[str, int]:
    con = db()
    counts = {"orders": 0, "fills": 0}
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            table = r.pop("table", None)
            if table not in REQUIRED:
                raise ValueError(f"line {lineno}: table must be orders or fills")
            missing = set(REQUIRED[table]) - set(r)
            if missing:
                raise ValueError(f"line {lineno}: missing {sorted(missing)}")
            counts[table] += insert(con, table, [r])
    con.close()
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    a = p.parse_args()
    print(import_jsonl(a.file))


if __name__ == "__main__":
    main()
