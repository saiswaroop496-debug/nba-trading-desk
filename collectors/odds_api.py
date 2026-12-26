"""Optional live/free-tier The Odds API collector (natural-key idempotent)."""
from __future__ import annotations

import argparse
import json
import os

from nba_lab.core import DATA, SESSION, db, insert, iso, now, provenance, record_id, temporal


def infer_period(market: str) -> str:
    for suffix, label in [("_q1", "q1"), ("_q2", "q2"), ("_q3", "q3"), ("_q4", "q4"), ("_h1", "h1"), ("_h2", "h2")]:
        if market.endswith(suffix):
            return label
    return "full_game"


def flatten(payload: list[dict], observed, t, sid: str) -> list[dict]:
    rows = []
    for event in payload:
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                updated = market.get("last_update") or book.get("last_update")
                for out in market.get("outcomes", []):
                    price = float(out["price"])
                    if price <= 1:
                        raise ValueError("Expected decimal odds > 1")
                    key = (event["id"], book["key"], market["key"], out["name"], out.get("description"), out.get("point"), updated or iso(observed))
                    rows.append(
                        dict(
                            record_id=record_id("odds_api", *key),
                            source_id=sid,
                            source_document_id=sid,
                            provider_event_id=event["id"],
                            game_id=None,
                            bookmaker=book["key"],
                            market=market["key"],
                            period=infer_period(market["key"]),
                            selection=out["name"],
                            player_name=out.get("description") or (out["name"] if market["key"].startswith("player_") else None),
                            player_id=None,
                            line=out.get("point"),
                            decimal_price=price,
                            source_updated_at=iso(updated) if updated else None,
                            observed_at=iso(observed),
                            max_stake=out.get("bet_limit"),
                            stake_currency=None,
                            is_live=None,
                            payload=None,
                            **temporal(
                                t,
                                event_time=updated or observed,
                                valid_from=updated or observed,
                                known_at=observed,
                                basis="source_timestamp" if updated else "collector_only",
                                precision="api_last_update_or_observation",
                            ),
                        )
                    )
    return rows


def collect(markets: list[str], regions: str, bookmakers: str | None = None) -> int:
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise SystemExit("Set ODDS_API_KEY to use this optional collector.")
    params = {"regions": regions, "markets": ",".join(markets), "oddsFormat": "decimal", "dateFormat": "iso", "includeBetLimits": "true"}
    if bookmakers:
        params["bookmakers"] = bookmakers
    url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
    sent = now()
    r = SESSION.get(url, params=params, headers={"x-api-key": key}, timeout=30)
    received = now()
    r.raise_for_status()
    payload = r.json()
    path = DATA / "raw" / "odds_api" / f"{sent.strftime('%Y%m%dT%H%M%S_%f')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sent_at": iso(sent), "received_at": iso(received), "response": payload}), encoding="utf-8")
    con = db()
    sid = provenance(con, source="the_odds_api_live", url=url, path=path, ingested_at=received, notes="Live snapshot")
    n = insert(con, "market_quotes", flatten(payload, received, received, sid))
    con.close()
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--markets", nargs="+", default=["h2h", "spreads", "totals"])
    p.add_argument("--regions", default="us")
    p.add_argument("--bookmakers")
    a = p.parse_args()
    print({"quotes": collect(a.markets, a.regions, a.bookmakers)})


if __name__ == "__main__":
    main()
