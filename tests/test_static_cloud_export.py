"""Unit test for the static cloud snapshot exporter (GitHub Pages / docs/)."""
from __future__ import annotations

import json
from pathlib import Path

from nba_lab.core import DATA
from scripts.export_static_desk import export_static


def test_export_static_generates_cloud_bundle(tmp_path: Path):
    if not (DATA / "nba.duckdb").exists():
        return
    res = export_static(out_dir=tmp_path)
    assert res["files"] >= 18
    index_html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "window.STATIC_CLOUD_MODE = true;" in index_html
    assert "window.STATIC_SYNC_TIME =" in index_html
    assert "window.STATIC_SYNC_TIME_IST =" in index_html
    assert (tmp_path / ".nojekyll").exists()

    expected_json = [
        "summary.json",
        "slate.json",
        "ledger.json",
        "live-games.json",
        "schedule-verify.json",
        "teams.json",
        "players.json",
        "ops-status.json",
        "execution-status.json",
        "cross-book.json",
        "market-validation.json",
        "onebet-odds.json",
        "gate7b-real.json",
        "self-improve.json",
        "props-vs-pinnacle.json",
        "totals-vs-pinnacle.json",
    ]
    data_dir = tmp_path / "data"
    for fname in expected_json:
        p = data_dir / fname
        assert p.exists(), f"Missing exported static payload: {fname}"
        json.loads(p.read_text(encoding="utf-8"))

    players = json.loads((data_dir / "players.json").read_text(encoding="utf-8"))
    assert len(players) > 500
    assert all(p.get("team_abbr") for p in players)
