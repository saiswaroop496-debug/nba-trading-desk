"""OddsPapi v4 NBA fixtures & odds collector (natural-key idempotent, PIT-safe).

Reads ``ODDSPAPI_API_KEY`` from the environment — never hardcode secrets.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from nba_lab.core import DATA, SESSION, db, insert, iso, now, provenance, record_id, temporal
from nba_lab.reference import resolve_team_id

BASE_URL = "https://api.oddspapi.io/v4"
NBA_SPORT_ID = 11
NBA_TOURNAMENT_ID = 132


def _get_json(endpoint: str, params: dict[str, Any], api_key: str) -> Any:
    query = {**params, "apiKey": api_key}
    url = f"{BASE_URL}/{endpoint}"
    for attempt in range(3):
        r = SESSION.get(url, params=query, timeout=30)
        if r.status_code == 429:
            time.sleep(3.0 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"OddsPapi rate limited excessively on /{endpoint}")


def _resolve_game_id(con, start_time: str | None, home_name: str | None, away_name: str | None) -> str | None:
    if not start_time or not home_name or not away_name:
        return None
    h_id = resolve_team_id(home_name)
    a_id = resolve_team_id(away_name)
    if not h_id or not a_id:
        return None
    try:
        dt = datetime.fromisoformat(str(start_time).replace("Z", "+00:00"))
        d0 = (dt - timedelta(days=1)).date().isoformat()
        d1 = (dt + timedelta(days=1)).date().isoformat()
        row = con.execute(
            """
            SELECT game_id FROM games
            WHERE home_team_id = ? AND away_team_id = ?
              AND game_date BETWEEN ?::DATE AND ?::DATE
            ORDER BY ABS(EPOCH(scheduled_start - ?::TIMESTAMPTZ)) ASC
            LIMIT 1
            """,
            [h_id, a_id, d0, d1, iso(dt)],
        ).fetchone()
        return str(row[0]) if row else None
    except Exception:
        return None


def _fetch_market_catalog(api_key: str) -> dict[str, dict[str, Any]]:
    """Fetch OddsPapi v4 basketball market catalog mapping marketId -> metadata & outcome names."""
    cache_path = DATA / "raw" / "oddspapi" / "markets_sport_11.json"
    items: list[dict[str, Any]] = []
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 86400 * 7:
        try:
            items = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            items = []
    if not items:
        raw = _get_json("markets", {"sportId": NBA_SPORT_ID}, api_key)
        if isinstance(raw, list):
            items = raw
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(items), encoding="utf-8")

    catalog: dict[str, dict[str, Any]] = {}
    for m in items:
        if not isinstance(m, dict) or m.get("marketId") is None:
            continue
        mid = str(m["marketId"])
        out_map = {
            str(o["outcomeId"]): str(o.get("outcomeName") or o["outcomeId"])
            for o in (m.get("outcomes") or [])
            if isinstance(o, dict) and o.get("outcomeId") is not None
        }
        catalog[mid] = {
            "market_type": str(m.get("marketType") or mid),
            "market_name": str(m.get("marketName") or mid),
            "stat_type": str(m.get("statType") or ""),
            "period": str(m.get("period") or "full_game"),
            "handicap": m.get("handicap"),
            "player_prop": bool(m.get("playerProp", False)),
            "outcomes": out_map,
        }
    return catalog


def _flatten_fixture_odds(
    fixture: dict[str, Any],
    odds_payload: dict[str, Any] | list[dict[str, Any]] | None,
    observed: datetime,
    sid: str,
    game_id: str | None,
    market_catalog: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not odds_payload:
        return []
    fid = str(fixture.get("fixtureId") or "")
    book_odds = odds_payload.get("bookmakerOdds") if isinstance(odds_payload, dict) else None
    if not isinstance(book_odds, dict):
        return []
    mcat = market_catalog or {}

    rows: list[dict[str, Any]] = []
    for book_slug, book_data in book_odds.items():
        if not isinstance(book_data, dict):
            continue
        markets = book_data.get("markets") or {}
        if not isinstance(markets, dict):
            continue
        for market_id, market_data in markets.items():
            if not isinstance(market_data, dict):
                continue
            meta = mcat.get(str(market_id), {})
            m_type = str(meta.get("market_type") or market_data.get("bookmakerMarketId") or market_id)
            stat_type = str(meta.get("stat_type") or "")
            is_prop = bool(meta.get("player_prop", False))
            if is_prop and stat_type and not m_type.startswith("player_"):
                canon_market = f"player_{stat_type}"
            elif m_type == "moneyline":
                canon_market = "h2h"
            else:
                canon_market = m_type
            raw_period = str(meta.get("period") or "result").lower()
            period = "full_game" if raw_period in ("result", "full_game") else raw_period
            out_names: dict[str, str] = meta.get("outcomes") or {}
            default_line = meta.get("handicap")

            outcomes = market_data.get("outcomes") or {}
            if not isinstance(outcomes, dict):
                continue
            for out_id, out_data in outcomes.items():
                if not isinstance(out_data, dict):
                    continue
                players = out_data.get("players") or {}
                if not isinstance(players, dict):
                    continue
                for player_key, pdata in players.items():
                    if not isinstance(pdata, dict):
                        continue
                    price = pdata.get("price")
                    if price is None:
                        continue
                    try:
                        dec_price = float(price)
                    except (TypeError, ValueError):
                        continue
                    if dec_price <= 1.0:
                        continue
                    updated = pdata.get("changedAt") or book_data.get("changedAt") or iso(observed)
                    line = pdata.get("handicap") if pdata.get("handicap") is not None else default_line
                    pname = pdata.get("playerName")
                    if not pname and str(player_key) not in ("0", "None", ""):
                        pname = str(player_key)
                    line_val = None
                    if line is not None and str(line).strip() != "":
                        try:
                            line_val = float(line)
                        except (TypeError, ValueError):
                            line_val = None
                    sel = str(pdata.get("outcomeName") or out_names.get(str(out_id)) or out_id)
                    key = (fid, str(book_slug), canon_market, period, sel, pname, line_val, str(updated))
                    rows.append(
                        dict(
                            record_id=record_id("oddspapi", *key),
                            source_id=sid,
                            source_document_id=sid,
                            provider_event_id=fid,
                            game_id=game_id,
                            bookmaker=str(book_slug),
                            market=canon_market,
                            period=period,
                            selection=sel,
                            player_name=pname,
                            player_id=None,
                            line=line_val,
                            decimal_price=dec_price,
                            source_updated_at=iso(updated) if updated else None,
                            observed_at=iso(observed),
                            max_stake=float(pdata["limit"]) if pdata.get("limit") is not None else None,
                            stake_currency=None,
                            is_live=bool(fixture.get("statusId") == 1),
                            payload=None,
                            **temporal(
                                observed,
                                event_time=updated or observed,
                                valid_from=updated or observed,
                                known_at=observed,
                                basis="source_timestamp" if pdata.get("changedAt") else "collector_only",
                                precision="api_changed_at_or_observation",
                            ),
                        )
                    )
    return rows


def collect(
    *,
    days_ahead: int = 2,
    bookmakers: str | None = None,
    tournament_id: int = NBA_TOURNAMENT_ID,
    max_fixtures: int = 20,
    include_live: bool = False,
) -> dict[str, int]:
    api_key = os.environ.get("ODDSPAPI_API_KEY")
    if not api_key:
        raise SystemExit("Set ODDSPAPI_API_KEY environment variable before running collectors.oddspapi.")

    sent = now()
    t_from = (sent - timedelta(hours=4)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_to = (sent + timedelta(days=days_ahead)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    fx_params: dict[str, Any] = {
        "tournamentId": tournament_id,
        "from": t_from,
        "to": t_to,
        "hasOdds": "true",
    }
    if not include_live:
        fx_params["statusId"] = 0  # Pre-match only (free tier blocks live odds with 403)

    fixtures = _get_json("fixtures", fx_params, api_key) or []
    fixtures = fixtures[:max_fixtures] if isinstance(fixtures, list) else []
    market_catalog = _fetch_market_catalog(api_key)

    con = db()
    try:
        all_rows: list[dict[str, Any]] = []
        raw_items: list[dict[str, Any]] = []
        received = now()
        raw_path = DATA / "raw" / "oddspapi" / f"nba_{sent.strftime('%Y%m%dT%H%M%S')}.json"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        # Placeholder ID filled consistently across flattened rows after writing raw snapshot
        sid = record_id("source_doc", "oddspapi_v4", str(raw_path), iso(received))

        for fx in fixtures:
            fid = fx.get("fixtureId")
            if not fid:
                continue
            params: dict[str, Any] = {"fixtureId": fid}
            if bookmakers:
                params["bookmakers"] = bookmakers
            odds_data = _get_json("odds", params, api_key)
            gid = _resolve_game_id(
                con,
                fx.get("startTime"),
                fx.get("participant1Name") or fx.get("homeTeam"),
                fx.get("participant2Name") or fx.get("awayTeam"),
            )
            raw_items.append({"fixture": fx, "game_id": gid, "odds": odds_data})
            all_rows.extend(_flatten_fixture_odds(fx, odds_data, received, sid, gid, market_catalog=market_catalog))
            time.sleep(0.6)

        raw_path.write_text(json.dumps({"sent_at": iso(sent), "received_at": iso(received), "items": raw_items}), encoding="utf-8")
        sid_recorded = provenance(
            con,
            source="oddspapi_v4",
            url=f"{BASE_URL}/odds",
            path=raw_path,
            ingested_at=received,
            notes=f"OddsPapi v4 NBA snapshot ({len(fixtures)} fixtures)",
        )
        for row in all_rows:
            row["source_id"] = sid_recorded
            row["source_document_id"] = sid_recorded
        n = insert(con, "market_quotes", all_rows) if all_rows else 0
        return {"fixtures": len(fixtures), "market_quotes_inserted": int(n)}
    finally:
        con.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days-ahead", type=int, default=2)
    p.add_argument("--bookmakers", help="Comma-separated bookmaker slugs (e.g. 1xbet,pinnacle,draftkings)")
    p.add_argument("--tournament-id", type=int, default=NBA_TOURNAMENT_ID)
    p.add_argument("--max-fixtures", type=int, default=20)
    p.add_argument("--include-live", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            collect(
                days_ahead=a.days_ahead,
                bookmakers=a.bookmakers,
                tournament_id=a.tournament_id,
                max_fixtures=a.max_fixtures,
                include_live=a.include_live,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
