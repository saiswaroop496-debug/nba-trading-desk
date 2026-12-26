"""Import the public CC0-labelled Kaggle daily odds compilation with natural keys & team-ID mapping."""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

from nba_lab.core import DATA, db, download, insert_df, iso, now, provenance, record_id
from nba_lab.reference import resolve_team_id

URL = "https://www.kaggle.com/api/v1/datasets/download/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024"


def _american_to_decimal(price: float | None) -> float | None:
    if price is None or pd.isna(price) or price == 0:
        return None
    p = float(price)
    return (1.0 + p / 100.0) if p > 0 else (1.0 + 100.0 / abs(p))


def parse_frame(df: pd.DataFrame, sid: str, t) -> list[dict]:
    rows = []
    for r in df.to_dict("records"):
        if not all(pd.notna(r.get(k)) for k in ["date", "home", "away", "whos_favored"]):
            continue
        date = pd.Timestamp(r["date"]).date().isoformat()
        home_raw = str(r["home"]).strip()
        away_raw = str(r["away"]).strip()
        home_id = resolve_team_id(home_raw) or home_raw
        away_id = resolve_team_id(away_raw) or away_raw
        key = f"{date}:{home_raw}:{away_raw}"
        fav = r["whos_favored"]
        if fav not in ("home", "away"):
            continue
        under = "away" if fav == "home" else "home"
        spread = abs(float(r["spread"])) if pd.notna(r.get("spread")) else None
        h2_spread = abs(float(r["h2_spread"])) if pd.notna(r.get("h2_spread")) else None
        specs = [
            ("spreads", fav, -spread if spread is not None else None, None),
            ("spreads", under, spread, None),
            ("totals", "over", r.get("total"), None),
            ("h2h", "home", None, r.get("moneyline_home")),
            ("h2h", "away", None, r.get("moneyline_away")),
            ("spreads_h2", fav, -h2_spread if h2_spread is not None else None, None),
            ("spreads_h2", under, h2_spread, None),
            ("totals_h2", "over", r.get("h2_total"), None),
        ]
        for market, selection, line, price in specs:
            if price is not None and pd.isna(price):
                price = None
            if line is not None and pd.isna(line):
                line = None
            settlement = None
            if market == "spreads" and selection == fav and pd.notna(r.get("id_spread")):
                settlement = {0: "loss", 1: "win", 2: "push"}.get(int(r["id_spread"]))
            if market == "totals" and selection == "over" and pd.notna(r.get("id_total")):
                settlement = {0: "loss", 1: "win", 2: "push"}.get(int(r["id_total"]))
            rows.append(
                dict(
                    record_id=record_id("kaggle_nba_betting", key, market, selection),
                    source_id=sid,
                    game_key=key,
                    game_id=None,
                    game_date=date,
                    home_team=home_id,
                    away_team=away_id,
                    provider="historical_compilation",
                    market=market,
                    selection=selection,
                    price_role="daily_unknown",
                    line=float(line) if line is not None else None,
                    american_price=int(price) if price is not None else None,
                    decimal_price=_american_to_decimal(price),
                    settlement=settlement,
                    payload=None,
                    event_time=None,
                    valid_from=date,
                    valid_to=None,
                    known_at=None,
                    ingested_at=iso(t),
                    knowledge_basis="unknown_backfill",
                    time_precision="date_bucket",
                )
            )
    return rows


def import_kaggle(path: Path | None = None, refresh: bool = False) -> int:
    t = now()
    path = path or DATA / "raw" / "kaggle" / "nba_odds.zip"
    if not path.exists() or refresh:
        download(URL, path)
    con = db()
    sid = provenance(
        con,
        source="kaggle_nba_betting",
        url=URL,
        path=path,
        ingested_at=t,
        license_note="Kaggle page declares CC0; underlying-source rights should still be reviewed.",
        notes="Daily summaries; natural-key upsert with resolved team_ids.",
    )
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError("Expected one CSV in Kaggle archive")
        df = pd.read_csv(io.BytesIO(z.read(names[0])))
    total = 0
    for start in range(0, len(df), 5000):
        rows = parse_frame(df.iloc[start : start + 5000], sid, t)
        total += insert_df(con, "daily_odds", pd.DataFrame(rows))
    con.close()
    return total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    print({"rows_inserted": import_kaggle(a.file, a.refresh)})


if __name__ == "__main__":
    main()
