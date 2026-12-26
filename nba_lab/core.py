"""Shared ingestion and bi-temporal warehouse utilities. All persisted timestamps are UTC."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NBA_DATA_DIR", ROOT / "data" / "warehouse"))
SEGREGATED = ROOT / "data" / "segregated"
UTC = timezone.utc

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "nba-pred-desk/0.2 (research)"

TEMPORAL = [
    "event_time",
    "valid_from",
    "valid_to",
    "known_at",
    "ingested_at",
    "knowledge_basis",
    "time_precision",
]


def now() -> datetime:
    return datetime.now(UTC)


def iso(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        return value
    ts = pd.Timestamp(value)
    return ts.tz_convert(UTC).isoformat() if ts.tzinfo else ts.tz_localize(UTC).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record_id(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join("" if p is None else str(p) for p in parts).encode()).hexdigest()


def download(url: str, destination: Path, *, timeout: int = 120, headers: dict[str, str] | None = None) -> tuple[Path, str | None]:
    """Download atomically via .part temp file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    r = SESSION.get(url, timeout=timeout, stream=True, headers=headers)
    r.raise_for_status()
    with tmp.open("wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            f.write(chunk)
    tmp.replace(destination)
    return destination, r.headers.get("Last-Modified")


def db(path: Path | None = None, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = path or DATA / "nba.duckdb"
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 4")
    if not read_only:
        con.execute((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    return con


def insert_df(con: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame) -> int:
    """Fast schema-validated batch upsert from a DataFrame."""
    if frame.empty:
        return 0
    frame = frame.copy()
    for col in ["event_time", "valid_from", "valid_to", "known_at", "ingested_at", "source_updated_at", "observed_at", "scheduled_start", "report_time", "quote_observed_at", "sent_at", "acknowledged_at", "closing_observed_at", "filled_at"]:
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], utc=True, errors="coerce")
    if "payload" in frame.columns:
        frame["payload"] = frame["payload"].map(
            lambda x: json.dumps(x, default=str) if (x is not None and not isinstance(x, str)) else x
        )
    declared = {
        r[0]: r[1]
        for r in con.execute(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name=?",
            [table],
        ).fetchall()
    }
    if not declared:
        raise ValueError(f"Unknown table {table}")
    unknown = set(frame.columns) - set(declared)
    if unknown:
        raise ValueError(f"{table}: undeclared columns {unknown}")
    if table not in ("dim_teams", "dim_players") and not set(TEMPORAL).issubset(frame.columns):
        raise ValueError(f"{table}: missing temporal contract")

    for col, typ in declared.items():
        if col not in frame.columns:
            frame[col] = None
        if typ == "JSON":
            frame[col] = frame[col].where(frame[col].notna(), None)
        elif typ in ("DOUBLE", "BIGINT", "INTEGER", "BOOLEAN") or typ.startswith("DECIMAL"):
            frame[col] = frame[col].astype(object).where(frame[col].notna(), None)

    frame = frame[list(declared)]
    verb = "INSERT OR IGNORE INTO" if table == "source_documents" else "INSERT OR REPLACE INTO"
    for start in range(0, len(frame), 10000):
        batch = frame.iloc[start : start + 10000]
        con.register("_ingest_frame", batch)
        try:
            con.execute(f"{verb} {table} BY NAME SELECT * FROM _ingest_frame")
        finally:
            con.unregister("_ingest_frame")
    return len(frame)


def insert(con: duckdb.DuckDBPyConnection, table: str, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    return insert_df(con, table, pd.DataFrame(rows))


def provenance(
    con: duckdb.DuckDBPyConnection,
    *,
    source: str,
    url: str,
    path: Path | None,
    ingested_at: datetime,
    source_modified: str | None = None,
    license_note: str = "",
    notes: str = "",
) -> str:
    file_hash = sha256(path) if path and path.exists() else ""
    rid = record_id(source, url, file_hash)
    insert(
        con,
        "source_documents",
        [
            dict(
                record_id=rid,
                source_id=source,
                source_url=url,
                local_path=str(path.relative_to(DATA)) if path and path.is_relative_to(DATA) else str(path) if path else None,
                sha256=file_hash or None,
                bytes=path.stat().st_size if path and path.exists() else None,
                source_modified=source_modified,
                license_note=license_note,
                notes=notes,
                event_time=None,
                valid_from=ingested_at,
                valid_to=None,
                known_at=ingested_at,
                ingested_at=ingested_at,
                knowledge_basis="collector",
                time_precision="request",
                payload=None,
            )
        ],
    )
    return rid


def temporal(
    ingested_at: datetime,
    *,
    event_time: Any = None,
    valid_from: Any = None,
    known_at: Any = None,
    basis: str = "unknown_backfill",
    precision: str = "unknown",
) -> dict[str, Any]:
    return dict(
        event_time=iso(event_time),
        valid_from=iso(valid_from),
        valid_to=None,
        known_at=iso(known_at),
        ingested_at=iso(ingested_at),
        knowledge_basis=basis,
        time_precision=precision,
    )


def json_default(x: Any) -> Any:
    if isinstance(x, datetime):
        return x.isoformat()
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(type(x))
