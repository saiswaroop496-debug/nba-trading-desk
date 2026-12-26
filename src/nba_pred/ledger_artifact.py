"""Hash-chained, idempotent append-only ledger artifact (data/published/ledger.jsonl).

Publishes a small, deterministic, tamper-evident JSONL ledger instead of committing
``nba.duckdb``. Commutative across local and CI appends via deterministic ``entry_id``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from nba_lab.core import ROOT

DEFAULT_LEDGER_PATH = ROOT / "data" / "published" / "ledger.jsonl"
ALLOWED_SOURCES = frozenset({"paper", "manual_1xbet", "ci"})


def entry_id(e: dict[str, Any]) -> str:
    key = f"{e.get('ts', '')}|{e.get('game_id', '')}|{e.get('side', '')}|{e.get('source', '')}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def load_ledger(path: Path = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def append_ledger(path: Path | str, new_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    p = Path(path)
    chain = load_ledger(p)
    seen = {e["entry_id"] for e in chain}
    prev = chain[-1]["entry_hash"] if chain else "0" * 64
    for raw in new_entries:
        e = dict(raw)
        if e.get("source") and str(e["source"]) not in ALLOWED_SOURCES:
            raise ValueError(f"Invalid ledger source '{e['source']}'. Expected one of {sorted(ALLOWED_SOURCES)}")
        eid = entry_id(e)
        if eid in seen:
            continue
        payload = json.dumps(e, sort_keys=True, default=str)
        ehash = hashlib.sha256((prev + payload).encode("utf-8")).hexdigest()
        rec = {"entry_id": eid, "prev_hash": prev, **e, "entry_hash": ehash}
        chain.append(rec)
        seen.add(eid)
        prev = ehash
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in chain:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    return chain


def verify_ledger_chain(path: Path | str = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"passed": True, "count": 0, "broken_at": None, "reason": "ledger_absent"}
    chain = load_ledger(p)
    prev = "0" * 64
    for idx, rec in enumerate(chain):
        if rec.get("prev_hash") != prev:
            return {"passed": False, "count": len(chain), "broken_at": idx, "reason": "prev_hash_mismatch"}
        stored_hash = rec.get("entry_hash")
        core = {k: v for k, v in rec.items() if k not in ("entry_id", "prev_hash", "entry_hash")}
        expected = hashlib.sha256((prev + json.dumps(core, sort_keys=True, default=str)).encode("utf-8")).hexdigest()
        if stored_hash != expected:
            return {"passed": False, "count": len(chain), "broken_at": idx, "reason": "entry_hash_mismatch"}
        prev = stored_hash
    by_source: dict[str, int] = {}
    for rec in chain:
        src = str(rec.get("source", "unknown"))
        by_source[src] = by_source.get(src, 0) + 1
    return {"passed": True, "count": len(chain), "by_source": by_source, "broken_at": None, "reason": "OK"}
