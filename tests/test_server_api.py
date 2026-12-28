"""End-to-end HTTP API contract tests for the FastAPI Trading Desk UI & all model endpoints."""
from __future__ import annotations

import socket
import threading
import time

import pytest
import requests
import uvicorn

from nba_lab.core import DATA
from nba_pred.server import app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def desk_url():
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(config)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if requests.get(f"{base}/api/summary", timeout=0.5).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    yield base
    srv.should_exit = True
    th.join(timeout=3.0)


def test_index_and_stateless_endpoints(desk_url: str):
    r_idx = requests.get(f"{desk_url}/", timeout=5)
    assert r_idx.status_code == 200
    for marker in (
        "Tonight's Slate",
        "Live In-Play Pricer",
        "Props Lab",
        "Star Elasticity",
        "Paper Desk",
        "6-Gate Audit",
        "Warehouse",
        "ESPN_ABBR_MAP",
        "normNbaAbbr",
        "_staticDevigPower",
        "_staticKellyPreview",
        "_staticSimGame",
        "_staticSimProp",
        "loadPinnacleBenchmarks",
        "p_under: Number(pUn.toFixed(4))",
    ):
        assert marker in r_idx.text

    r_live = requests.get(
        f"{desk_url}/api/live",
        params={
            "period": 4,
            "clock_sec": 95,
            "home_score": 104,
            "away_score": 102,
            "pre_margin": 2.0,
            "pre_total": 222.0,
            "target_total_line": 224.5,
            "is_break": "true",
            "market_price_home": 0.60,
            "market_price_over": 0.15,
        },
        timeout=5,
    )
    assert r_live.status_code == 200
    live = r_live.json()
    assert 0.5 < live["fair_home_win_prob"] < 0.99
    assert "kelly_home" in live and "kelly_over" in live

    r_dv = requests.post(f"{desk_url}/api/devig", json={"american_a": -110, "american_b": -110}, timeout=5)
    assert r_dv.status_code == 200
    dv = r_dv.json()
    assert abs(dv["power_fair_a"] + dv["power_fair_b"] - 1.0) < 1e-4

    r_sim = requests.post(
        f"{desk_url}/api/sim/game",
        json={"pre_margin": 3.5, "pre_total_reg": 224.0, "expected_pace": 99.0, "total_line": 225.5, "n_sims": 1000},
        timeout=5,
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert 0.0 < sim["prob_home_win"] < 1.0
    assert len(sim["alt_total_ladder"]) == 7

    r_prop = requests.post(
        f"{desk_url}/api/sim/prop",
        json={
            "base_minutes": 33.0,
            "pts_per_min": 0.72,
            "reb_per_min": 0.18,
            "ast_per_min": 0.18,
            "fg3m_per_min": 0.08,
            "pf_per_min": 0.06,
            "stat": "pts",
            "line": 22.5,
            "price_over": 0.45,
            "n_sims": 1000,
        },
        timeout=5,
    )
    assert r_prop.status_code == 200
    prop = r_prop.json()
    assert prop["stat"] == "pts" and "histogram" in prop and prop["kelly_over"] is not None


def test_warehouse_backed_desk_endpoints(desk_url: str, monkeypatch):
    if not (DATA / "nba.duckdb").exists():
        pytest.skip("Warehouse not bootstrapped")

    import nba_pred.server as srv_mod

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"events": []}

    monkeypatch.setattr(srv_mod.SESSION, "get", lambda *a, **kw: _FakeResp())

    assert requests.get(f"{desk_url}/api/summary", timeout=5).status_code == 200
    r_slate = requests.get(f"{desk_url}/api/slate", timeout=5)
    assert r_slate.status_code == 200
    slate_rows = r_slate.json()
    if slate_rows:
        assert "home_name" in slate_rows[0] and "away_name" in slate_rows[0] and "favored_name" in slate_rows[0]
    r_lg = requests.get(f"{desk_url}/api/live-games", timeout=5)
    assert r_lg.status_code == 200
    r_sv = requests.get(f"{desk_url}/api/schedule-verify", timeout=15)
    assert r_sv.status_code == 200
    assert "all_matched" in r_sv.json() and len(r_sv.json()["dates"]) == 2

    ledger = requests.get(f"{desk_url}/api/ledger", timeout=5)
    assert ledger.status_code == 200
    assert "bets" in ledger.json() and "total_bets" in ledger.json()

    teams = requests.get(f"{desk_url}/api/teams", timeout=5)
    assert teams.status_code == 200 and len(teams.json()) == 30

    players = requests.get(f"{desk_url}/api/players", params={"team_id": "1610612760", "min_season": 2025}, timeout=5)
    assert players.status_code == 200 and len(players.json()) > 0

    el = requests.get(
        f"{desk_url}/api/elasticity",
        params={"team_id": "1610612760", "absent_ids": "1628983", "before_date": "2026-12-01"},
        timeout=5,
    )
    assert el.status_code == 200 and len(el.json()) > 0

    kp = requests.post(
        f"{desk_url}/api/kelly-preview",
        json={"game_id": "0022600312", "fair_prob": 0.72, "price_prob": 0.58, "bankroll": 10000.0},
        timeout=5,
    )
    assert kp.status_code == 200 and "stake_usd" in kp.json()

    ops = requests.get(f"{desk_url}/api/ops/status", timeout=5)
    assert ops.status_code == 200
    ops_json = ops.json()
    assert ops_json["monitor"]["leakage_scanner"]["passed"] is True
    assert ops_json["table_counts"]["dim_teams"] == 30

    players_all = requests.get(f"{desk_url}/api/players", params={"min_season": 2026, "limit": 600}, timeout=5)
    assert players_all.status_code == 200 and len(players_all.json()) > 200

    pvp = requests.get(f"{desk_url}/api/props-vs-pinnacle", timeout=5)
    assert pvp.status_code == 200 and isinstance(pvp.json(), dict)

    tvp = requests.get(f"{desk_url}/api/totals-vs-pinnacle", timeout=5)
    assert tvp.status_code == 200 and isinstance(tvp.json(), dict)
