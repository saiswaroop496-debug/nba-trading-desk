"""Archive current official NBA referee assignments (idempotent natural key)."""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from nba_lab.core import DATA, db, download, insert, now, provenance, record_id, temporal

URL = "https://official.nba.com/referee-assignments/"


def parse(html: str, assignment_date: str, t) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    table = next((tb for tb in soup.find_all("table") if "Crew Chief" in tb.get_text()), None)
    if table is None:
        raise ValueError("No referee assignment table found; upstream markup may have changed")
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) < 4 or cells[0] == "Game" or "@" not in cells[0]:
            continue
        for role, text in zip(["crew_chief", "referee", "umpire", "alternate"], cells[1:5]):
            if not text or text.lower() in ("n/a", "none"):
                continue
            m = re.match(r"(.+?)\s*\(#(\d+)\)", text)
            name, number = (m.group(1), m.group(2)) if m else (text, None)
            rows.append(
                dict(
                    record_id=record_id("nba_official_refs", assignment_date, cells[0], role, name),
                    source_id="nba_official_refs",
                    game_label=cells[0],
                    game_id=None,
                    assignment_date=assignment_date,
                    official_name=name,
                    official_number=number,
                    role=role,
                    payload=None,
                    **temporal(t, valid_from=assignment_date, known_at=t, basis="collector", precision="date_and_observation"),
                )
            )
    return rows


def collect(local: Path | None = None) -> int:
    t = now()
    date = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    if local:
        html = local.read_text(encoding="utf-8")
        path = local
        url = local.resolve().as_uri()
    else:
        path, _ = download(URL, DATA / "raw" / "nba_official" / f"referees_{t.strftime('%Y%m%dT%H%M%S_%f')}.html")
        html = path.read_text(encoding="utf-8")
        url = URL
    rows = parse(html, date, t)
    con = db()
    sid = provenance(con, source="nba_official_refs", url=url, path=path, ingested_at=t, notes="Natural-key upsert.")
    for r in rows:
        r["source_id"] = sid
    n = insert(con, "official_assignments", rows)
    con.close()
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path)
    a = p.parse_args()
    print({"assignments": collect(a.file)})


if __name__ == "__main__":
    main()
