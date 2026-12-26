"""Provider-agnostic exchange orderbook collector (Kalshi/Polymarket public APIs + generic JSONL)."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from nba_lab.core import DATA, SESSION, db, insert, iso, now, provenance, record_id, temporal


def compute_microprice(best_bid: float | None, best_ask: float | None, bid_size: float | None, ask_size: float | None) -> tuple[float | None, float | None]:
    if best_bid is None or best_ask is None:
        return None, None
    mid = 0.5 * (best_bid + best_ask)
    if bid_size and ask_size and (bid_size + ask_size) > 0:
        micro = (best_bid * ask_size + best_ask * bid_size) / (bid_size + ask_size)
    else:
        micro = mid
    return mid, micro


def collect_kalshi_nba(series_ticker: str = "KXNBAGAME") -> int:
    """Pull free public Kalshi NBA markets (no auth required for public market/orderbook reads)."""
    t = now()
    url = "https://api.elections.kalshi.com/trade-api/v2/markets"
    r = SESSION.get(url, params={"series_ticker": series_ticker, "status": "open", "limit": 100}, timeout=15)
    r.raise_for_status()
    markets = r.json().get("markets", [])
    path = DATA / "raw" / "exchange" / f"kalshi_{series_ticker}_{t.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(markets), encoding="utf-8")

    con = db()
    sid = provenance(con, source="kalshi_public", url=url, path=path, ingested_at=t, notes="Public exchange snapshot")
    rows = []
    for m in markets:
        yb = (m.get("yes_bid") or 0) / 100.0 if m.get("yes_bid") is not None else None
        ya = (m.get("yes_ask") or 0) / 100.0 if m.get("yes_ask") is not None else None
        b_sz = float(m.get("yes_bid_size")) if m.get("yes_bid_size") is not None else None
        a_sz = float(m.get("yes_ask_size")) if m.get("yes_ask_size") is not None else None
        mid, micro = compute_microprice(yb, ya, b_sz, a_sz)
        rows.append(
            dict(
                record_id=record_id("kalshi", m["ticker"], iso(t)),
                source_id=sid,
                exchange="kalshi",
                market_ticker=m["ticker"],
                game_id=None,
                market="h2h",
                period="full_game",
                selection=m.get("yes_sub_title") or m.get("title", "yes"),
                player_id=None,
                line=None,
                side="yes",
                best_bid_prob=yb,
                best_ask_prob=ya,
                bid_size=float(m.get("yes_bid_size") or 0) if m.get("yes_bid_size") is not None else None,
                ask_size=float(m.get("yes_ask_size") or 0) if m.get("yes_ask_size") is not None else None,
                mid_prob=mid,
                microprice_prob=micro,
                commission_rate=0.015,
                is_live=False,
                period_num=None,
                clock_seconds=None,
                home_score=None,
                away_score=None,
                observed_at=iso(t),
                payload=None,
                **temporal(t, event_time=t, valid_from=t, known_at=t, basis="collector", precision="exchange_snapshot"),
            )
        )
    n = insert(con, "exchange_orderbook", rows)
    con.close()
    return n


def collect_polymarket_nba(limit: int = 50) -> int:
    """Pull free public Polymarket NBA markets via Gamma + CLOB APIs (no auth required)."""
    t = now()
    gamma_url = "https://gamma-api.polymarket.com/events"
    r = SESSION.get(
        gamma_url,
        params={"tag_slug": "nba", "active": "true", "closed": "false", "limit": limit},
        timeout=15,
    )
    r.raise_for_status()
    events = r.json()
    if not isinstance(events, list):
        events = events.get("data", []) if isinstance(events, dict) else []

    path = DATA / "raw" / "exchange" / f"polymarket_nba_{t.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(events), encoding="utf-8")

    con = db()
    sid = provenance(
        con,
        source="polymarket_public",
        url=gamma_url,
        path=path,
        ingested_at=t,
        notes="Public Polymarket Gamma/CLOB NBA snapshot",
    )
    rows = []
    for ev in events:
        for m in ev.get("markets", []) or []:
            best_bid = float(m["bestBid"]) if m.get("bestBid") is not None else None
            best_ask = float(m["bestAsk"]) if m.get("bestAsk") is not None else None
            bid_sz: float | None = None
            ask_sz: float | None = None

            clob_ids = m.get("clobTokenIds")
            if isinstance(clob_ids, str):
                try:
                    clob_ids = json.loads(clob_ids)
                except json.JSONDecodeError:
                    clob_ids = []
            if (best_bid is None or best_ask is None) and isinstance(clob_ids, list) and clob_ids:
                book_r = SESSION.get("https://clob.polymarket.com/book", params={"token_id": clob_ids[0]}, timeout=10)
                if book_r.ok:
                    book = book_r.json()
                    bids = book.get("bids") or []
                    asks = book.get("asks") or []
                    if bids:
                        best_bid = float(bids[0]["price"])
                        bid_sz = float(bids[0]["size"])
                    if asks:
                        best_ask = float(asks[0]["price"])
                        ask_sz = float(asks[0]["size"])

            ticker = str(m.get("conditionId") or m.get("id") or m.get("slug") or "")
            if not ticker:
                continue
            mid, micro = compute_microprice(best_bid, best_ask, bid_sz, ask_sz)
            rows.append(
                dict(
                    record_id=record_id("polymarket", ticker, iso(t)),
                    source_id=sid,
                    exchange="polymarket",
                    market_ticker=ticker,
                    game_id=None,
                    market="h2h",
                    period="full_game",
                    selection=m.get("groupItemTitle") or m.get("question") or ev.get("title") or "yes",
                    player_id=None,
                    line=None,
                    side="yes",
                    best_bid_prob=best_bid,
                    best_ask_prob=best_ask,
                    bid_size=bid_sz,
                    ask_size=ask_sz,
                    mid_prob=mid,
                    microprice_prob=micro,
                    commission_rate=0.0,
                    is_live=False,
                    period_num=None,
                    clock_seconds=None,
                    home_score=None,
                    away_score=None,
                    observed_at=iso(t),
                    payload=None,
                    **temporal(t, event_time=t, valid_from=t, known_at=t, basis="collector", precision="exchange_snapshot"),
                )
            )
    n = insert(con, "exchange_orderbook", rows)
    con.close()
    return n


def import_orderbook_jsonl(file_path: Path) -> int:
    t = now()
    con = db()
    rows = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            mid, micro = compute_microprice(r.get("best_bid_prob"), r.get("best_ask_prob"), r.get("bid_size"), r.get("ask_size"))
            r.setdefault("mid_prob", mid)
            r.setdefault("microprice_prob", micro)
            r.setdefault("record_id", record_id(r["exchange"], r["market_ticker"], r["side"], r["observed_at"]))
            r.setdefault("ingested_at", iso(t))
            r.setdefault("known_at", r["observed_at"])
            r.setdefault("knowledge_basis", "collector")
            r.setdefault("time_precision", "exchange_snapshot")
            rows.append(r)
    n = insert(con, "exchange_orderbook", rows)
    con.close()
    return n


def _parse_iso_ts(val: str | None) -> datetime | None:
    if not val:
        return None
    s = str(val).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def import_browser_scrape_jsonl(
    file_path: Path,
    *,
    max_gap_seconds: float = 180.0,
    db_path: Path | None = None,
) -> dict:
    """Gap-aware browser-scrape JSONL importer (Tighten #3).

    - Records ``known_at = retrieval_time`` (never back-dating to earlier observed_at).
    - Tags ``source_method="browser_scrape"`` in payload and ``knowledge_basis="browser_scrape"``.
    - Inserts explicit gap markers when ``is_gap=True`` or when elapsed time between consecutive
      snapshots for the same ``(exchange, market_ticker, side)`` exceeds ``max_gap_seconds``.
    - NEVER forward-fills ``best_bid_prob``, ``best_ask_prob``, ``mid_prob``, or ``microprice_prob``
      across missed snapshots or gaps.
    """
    t = now()
    con = db(db_path) if db_path is not None else db()
    sid = provenance(
        con,
        source="browser_scrape",
        url="browser_scrape://local",
        path=file_path,
        ingested_at=t,
        notes="Gap-aware browser-scrape exchange orderbook JSONL",
    )
    raw_records: list[dict] = []
    with Path(file_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw_records.append(json.loads(line))

    rows: list[dict] = []
    last_ts_by_key: dict[tuple[str, str, str], datetime] = {}
    gaps_marked = 0

    for idx, raw in enumerate(raw_records):
        r = dict(raw)
        # Normalize alternative venue/bid/ask/depth_usd/server_time schema if supplied
        exchange = str(r.get("exchange") or r.get("venue") or "kalshi")
        ticker = str(r.get("market_ticker") or r.get("venue_market_id") or "")
        side = str(r.get("side") or "yes")
        retrieval_time = str(r.get("retrieval_time") or r.get("known_at") or iso(t))
        observed_at = str(r.get("observed_at") or r.get("server_time") or retrieval_time)
        yb_raw = r.get("best_bid_prob") if "best_bid_prob" in r else r.get("bid")
        ya_raw = r.get("best_ask_prob") if "best_ask_prob" in r else r.get("ask")
        bsz_raw = r.get("bid_size") if "bid_size" in r else r.get("depth_usd")
        fee_model = "polymarket_v3" if exchange.lower() in ("polymarket", "poly") else "kalshi_nonlinear_v1"
        rt_dt = _parse_iso_ts(retrieval_time)
        key = (exchange, ticker, side)

        if rt_dt is not None and key in last_ts_by_key:
            dt_sec = (rt_dt - last_ts_by_key[key]).total_seconds()
            if dt_sec > float(max_gap_seconds):
                gap_ts = iso(rt_dt)
                gap_payload = {
                    "source_method": "browser_scrape",
                    "retrieval_time": retrieval_time,
                    "is_gap": True,
                    "gap_detected": True,
                    "gap_seconds": round(dt_sec, 3),
                    "reason": "MISSED_SNAPSHOT_GAP",
                }
                rows.append(
                    dict(
                        record_id=record_id("browser_scrape_gap", exchange, ticker, side, gap_ts, str(idx)),
                        source_id=r.get("source_id") or sid,
                        exchange=exchange,
                        market_ticker=ticker,
                        game_id=r.get("game_id"),
                        market=str(r.get("market") or "h2h"),
                        period=str(r.get("period") or "full_game"),
                        selection=str(r.get("selection") or "yes"),
                        player_id=r.get("player_id"),
                        line=r.get("line"),
                        side=side,
                        best_bid_prob=None,
                        best_ask_prob=None,
                        bid_size=None,
                        ask_size=None,
                        mid_prob=None,
                        microprice_prob=None,
                        commission_rate=r.get("commission_rate"),
                        is_live=bool(r.get("is_live", False)),
                        period_num=r.get("period_num"),
                        clock_seconds=r.get("clock_seconds"),
                        home_score=r.get("home_score"),
                        away_score=r.get("away_score"),
                        observed_at=gap_ts,
                        event_time=gap_ts,
                        valid_from=gap_ts,
                        valid_to=None,
                        known_at=retrieval_time,
                        ingested_at=iso(t),
                        knowledge_basis="browser_scrape_gap",
                        time_precision="gap_marker",
                        payload=json.dumps(gap_payload),
                    )
                )
                gaps_marked += 1

        explicit_gap = bool(r.get("is_gap", False) or r.get("gap_detected", False))
        yb = None if explicit_gap else yb_raw
        ya = None if explicit_gap else ya_raw
        bsz = None if explicit_gap else bsz_raw
        asz = None if explicit_gap else r.get("ask_size")
        mid, micro = (None, None) if explicit_gap else compute_microprice(yb, ya, bsz, asz)
        if explicit_gap:
            gaps_marked += 1

        existing_payload = r.get("payload")
        if isinstance(existing_payload, str):
            try:
                payload_dict = json.loads(existing_payload)
            except json.JSONDecodeError:
                payload_dict = {"raw_payload": existing_payload}
        elif isinstance(existing_payload, dict):
            payload_dict = dict(existing_payload)
        else:
            payload_dict = {}

        payload_dict.update(
            {
                "source_method": "browser_scrape",
                "fee_model": fee_model,
                "retrieval_time": retrieval_time,
                "server_time": r.get("server_time"),
                "is_gap": explicit_gap,
            }
        )

        rows.append(
            dict(
                record_id=r.get("record_id") or record_id("browser_scrape", exchange, ticker, side, retrieval_time, str(idx)),
                source_id=r.get("source_id") or sid,
                exchange=exchange,
                market_ticker=ticker,
                game_id=r.get("game_id"),
                market=str(r.get("market") or "h2h"),
                period=str(r.get("period") or "full_game"),
                selection=str(r.get("selection") or "yes"),
                player_id=r.get("player_id"),
                line=r.get("line"),
                side=side,
                best_bid_prob=yb,
                best_ask_prob=ya,
                bid_size=bsz,
                ask_size=asz,
                mid_prob=mid,
                microprice_prob=micro,
                commission_rate=r.get("commission_rate"),
                is_live=bool(r.get("is_live", False)),
                period_num=r.get("period_num"),
                clock_seconds=r.get("clock_seconds"),
                home_score=r.get("home_score"),
                away_score=r.get("away_score"),
                observed_at=observed_at,
                event_time=r.get("event_time") or observed_at,
                valid_from=r.get("valid_from") or observed_at,
                valid_to=r.get("valid_to"),
                known_at=retrieval_time,
                ingested_at=iso(t),
                knowledge_basis="browser_scrape_gap" if explicit_gap else "browser_scrape",
                time_precision="gap_marker" if explicit_gap else "browser_scrape_snapshot",
                payload=json.dumps(payload_dict),
            )
        )
        if rt_dt is not None:
            last_ts_by_key[key] = rt_dt

    n = insert(con, "exchange_orderbook", rows)
    con.close()
    return {
        "inserted": int(n),
        "rows": len(rows),
        "gaps_marked": int(gaps_marked),
        "source_method": "browser_scrape",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kalshi", action="store_true")
    p.add_argument("--polymarket", action="store_true")
    p.add_argument("--jsonl", type=Path)
    p.add_argument("--browser-jsonl", type=Path)
    a = p.parse_args()
    if a.kalshi:
        print({"kalshi_quotes": collect_kalshi_nba()})
    if a.polymarket:
        print({"polymarket_quotes": collect_polymarket_nba()})
    if a.jsonl:
        print({"jsonl_quotes": import_orderbook_jsonl(a.jsonl)})
    if a.browser_jsonl:
        print(import_browser_scrape_jsonl(a.browser_jsonl))


if __name__ == "__main__":
    main()
