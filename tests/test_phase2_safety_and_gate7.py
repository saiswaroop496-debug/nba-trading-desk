"""Phase 2 & 3 safety, gap-aware ingestion, fold-local PMF, risk caps, and Gate 7 tests."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from collectors.exchange_feed import import_browser_scrape_jsonl
from nba_lab.core import db, insert, iso, provenance, temporal
from nba_pred.microstructure import compute_quote_toxicity, compute_vpin_toxicity
from nba_pred.overtime import fit_empirical_ot_points_pmf_from_df, fit_margin_pmf_model
from nba_pred.paper import (
    PAPER_ONLY,
    check_live_execution_allowed,
    paper_ledger_entries,
    place_paper_bet,
    reconcile_paper_settlements,
)
from nba_pred.risk import fractional_kelly_exchange, slate_ot_stress_check
from nba_pred.rl_timing import ACTIONS, SHADOW_ONLY, fit_value_iteration
from nba_pred.server import LiveExecuteRequest, api_execution_status, api_live_execute


def _make_temp_warehouse(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_nba.duckdb"
    con = db(db_path)
    con.close()
    return db_path


def test_paper_only_lock():
    assert PAPER_ONLY is True
    status = check_live_execution_allowed()
    assert status["allowed"] is False
    assert status["paper_only"] is True

    exec_status = api_execution_status()
    assert exec_status["allowed"] is False
    assert exec_status["paper_only"] is True

    with pytest.raises(HTTPException) as exc_info:
        api_live_execute(
            LiveExecuteRequest(
                game_id="0022600001",
                exchange="kalshi",
                market="h2h",
                selection="home",
                fair_prob=0.62,
                price_prob=0.52,
                bankroll=10000.0,
                allow_live_override=True,
            )
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "PAPER_ONLY_LOCK"
    assert exc_info.value.detail["allowed"] is False


def test_lock_fails_closed_on_db_error(tmp_path: Path):
    missing = check_live_execution_allowed(
        db_path=tmp_path / "does_not_exist.duckdb",
        allow_live_override=True,
    )
    assert missing["allowed"] is False
    assert any("db_missing" in r for r in missing["reasons"])

    corrupt_path = tmp_path / "corrupt.duckdb"
    corrupt_path.write_text("not a duckdb file", encoding="utf-8")
    corrupt = check_live_execution_allowed(
        db_path=corrupt_path,
        allow_live_override=True,
    )
    assert corrupt["allowed"] is False
    assert len(corrupt["reasons"]) > 0


def test_no_auto_unlock(tmp_path: Path):
    db_path = _make_temp_warehouse(tmp_path)
    eval_path = tmp_path / "model_evaluation.json"
    eval_path.write_text(
        json.dumps({"seven_gates": {f"gate_{i}": {"passed": True} for i in range(1, 8)}}),
        encoding="utf-8",
    )
    # Even with all 7 gates passing and allow_live_override=True, 0 settled bets stays locked
    status = check_live_execution_allowed(
        db_path=db_path,
        eval_path=eval_path,
        allow_live_override=True,
    )
    assert status["allowed"] is False
    assert status["settled_bets"] == 0
    assert any("settled_bets_below_min" in r for r in status["reasons"])

    # Even without override, it never auto-unlocks
    status_no_override = check_live_execution_allowed(
        db_path=db_path,
        eval_path=eval_path,
        allow_live_override=False,
    )
    assert status_no_override["allowed"] is False
    assert "allow_live_override_false" in status_no_override["reasons"]


def test_action_granularity_matches_cadence():
    assert SHADOW_ONLY is True
    assert ACTIONS == ("abstain", "bet_now", "wait_next_snapshot", "wait_until_dead_ball")
    for forbidden in ("wait_1s", "wait_3s", "wait_5s"):
        assert forbidden not in ACTIONS

    vpin_disabled = compute_vpin_toxicity(has_trade_prints=False)
    assert vpin_disabled["enabled"] is False
    assert vpin_disabled["vpin"] is None
    assert vpin_disabled["reason"] == "NO_TRADE_PRINTS"

    # Must reject min_paths < 200 and < 200 real trajectories
    with pytest.raises(ValueError):
        fit_value_iteration([[{"edge": 0.03, "is_synthetic": True}]], min_paths=1)
    res_small = fit_value_iteration([[{"edge": 0.03}]] * 50, min_paths=200)
    assert res_small["trained"] is False


def test_no_forward_fill_across_gaps(tmp_path: Path):
    db_path = _make_temp_warehouse(tmp_path)
    jsonl_path = tmp_path / "browser_scrape.jsonl"
    records = [
        {
            "exchange": "kalshi",
            "market_ticker": "KXNBAGAME-TEST-1",
            "side": "yes",
            "observed_at": "2026-12-19T12:00:00Z",
            "retrieval_time": "2026-12-19T12:00:05Z",
            "best_bid_prob": 0.54,
            "best_ask_prob": 0.56,
            "bid_size": 100.0,
            "ask_size": 100.0,
        },
        # 10 minutes later (> 180s max_gap_seconds) -> explicit gap marker inserted before this row
        {
            "exchange": "kalshi",
            "market_ticker": "KXNBAGAME-TEST-1",
            "side": "yes",
            "observed_at": "2026-12-19T12:10:00Z",
            "retrieval_time": "2026-12-19T12:10:05Z",
            "best_bid_prob": 0.60,
            "best_ask_prob": 0.62,
            "bid_size": 120.0,
            "ask_size": 80.0,
        },
        # Explicit gap record must remain null (never forward-filled)
        {
            "exchange": "kalshi",
            "market_ticker": "KXNBAGAME-TEST-1",
            "side": "yes",
            "observed_at": "2026-12-19T12:11:00Z",
            "retrieval_time": "2026-12-19T12:11:05Z",
            "is_gap": True,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    res = import_browser_scrape_jsonl(jsonl_path, max_gap_seconds=180.0, db_path=db_path)
    assert res["gaps_marked"] == 2
    assert res["source_method"] == "browser_scrape"

    con = db(db_path, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT best_bid_prob, best_ask_prob, mid_prob, microprice_prob,
                   CAST(known_at AS VARCHAR) AS known_at,
                   knowledge_basis, payload
            FROM exchange_orderbook
            ORDER BY observed_at ASC, knowledge_basis DESC
            """
        ).fetchall()
    finally:
        con.close()

    assert len(rows) == 4
    gap_rows = [r for r in rows if r[5] == "browser_scrape_gap"]
    assert len(gap_rows) == 2
    for g in gap_rows:
        assert g[0] is None and g[1] is None and g[2] is None and g[3] is None
        payload = json.loads(g[6])
        assert payload["source_method"] == "browser_scrape"
        assert payload["is_gap"] is True

    # Normal row has known_at == retrieval_time (12:00:05, not observed_at 12:00:00)
    first_snap = [r for r in rows if r[5] == "browser_scrape"][0]
    assert "12:00:05" in first_snap[4]
    assert json.loads(first_snap[6])["source_method"] == "browser_scrape"

    # Toxicity skips transitions across explicit gap markers
    tox = compute_quote_toxicity(
        [
            {"observed_at": "2026-12-19T12:00:05Z", "best_bid_prob": 0.54, "best_ask_prob": 0.56, "bid_size": 100, "ask_size": 100},
            {"observed_at": "2026-12-19T12:05:00Z", "is_gap": True},
            {"observed_at": "2026-12-19T12:10:05Z", "best_bid_prob": 0.60, "best_ask_prob": 0.62, "bid_size": 120, "ask_size": 80},
        ]
    )
    assert tox["n_valid_transitions"] == 0


def test_fold_local_pmf_normalization():
    rng = np.random.default_rng(7)
    n = 300
    mu_m = rng.normal(0.0, 5.0, size=n)
    reg_m = np.round(mu_m + rng.normal(0.0, 12.0, size=n)).astype(int)
    fold_df = pd.DataFrame(
        {
            "mu_margin": mu_m,
            "reg_margin": reg_m,
            "is_ot": (reg_m == 0).astype(int),
        }
    )
    pmf = fit_margin_pmf_model(fold_df)
    for test_mu in (-12.5, -2.0, 0.0, 3.5, 14.0):
        margins, probs = pmf.pmf(test_mu)
        assert len(margins) == len(probs)
        assert np.all(probs >= 0.0)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-9)

    ot_df = pd.DataFrame(
        {
            "total_pts": [220, 224, 240, 245, 252, 260, 218, 232, 248, 255, 238, 242, 250, 262, 215],
            "is_ot": [0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        }
    )
    ot_pmf = fit_empirical_ot_points_pmf_from_df(ot_df, min_ot_games=5)
    weights = np.asarray(list(ot_pmf["points_pmf"].values()), dtype=float)
    assert len(weights) > 0
    assert np.all(weights >= 0.0)
    assert np.isclose(np.sum(weights), 1.0, atol=1e-9)


def test_depth_and_slate_ot_caps():
    dec = fractional_kelly_exchange(
        fair_prob=0.68,
        price_prob=0.50,
        commission_rate=0.015,
        market_depth_usd=100.0,
        bankroll_usd=10000.0,
        max_depth_participation=0.25,
    )
    assert dec.approved is True
    # Max stake = 25% of $100 depth = $25 -> 0.0025 of $10,000 bankroll
    assert dec.stake_fraction <= 0.0025 + 1e-9

    slate = [
        {"game_id": "g1", "stake_fraction": 0.03, "market": "totals", "selection": "over", "ot_beta": 1.0},
        {"game_id": "g2", "stake_fraction": 0.03, "market": "totals", "selection": "over", "ot_beta": 1.0},
        {"game_id": "g3", "stake_fraction": 0.03, "market": "totals", "selection": "over", "ot_beta": 1.0},
    ]
    stress = slate_ot_stress_check(slate, max_slate_ot_loss=0.06, per_game_ot_cap=0.035)
    assert stress["approved"] is False
    assert stress["scale_factor"] < 1.0
    assert stress["slate_ot_exposure"] > 0.06


def test_provisional_settlement_restatement(tmp_path: Path):
    db_path = _make_temp_warehouse(tmp_path)
    con = db(db_path)
    t_game = datetime(2026, 12, 18, 19, 0, tzinfo=timezone.utc)
    sid = provenance(con, source="test", url="test://local", path=None, ingested_at=t_game, notes="test")
    insert(
        con,
        "dim_teams",
        [
            {"team_id": "H1", "abbreviation": "HOM", "full_name": "Home Team", "city": "Home", "arena_name": "Arena", "altitude_m": 100.0, "timezone": "America/New_York"},
            {"team_id": "A1", "abbreviation": "AWY", "full_name": "Away Team", "city": "Away", "arena_name": "Arena2", "altitude_m": 100.0, "timezone": "America/Los_Angeles"},
        ],
    )
    insert(
        con,
        "games",
        [
            {
                "record_id": "g_rec_1",
                "source_id": sid,
                "game_id": "0022609999",
                "season": 2027,
                "game_date": "2026-12-18",
                "scheduled_start": iso(t_game),
                "home_team_id": "H1",
                "away_team_id": "A1",
                "neutral_site": False,
                "game_type": "regular_season",
                **temporal(t_game, event_time=t_game, valid_from=t_game, known_at=t_game, basis="test", precision="exact"),
            }
        ],
    )
    insert(
        con,
        "team_game_logs",
        [
            {"record_id": "tgl_h", "source_id": sid, "game_id": "0022609999", "team_id": "H1", "season": 2027, "game_date": "2026-12-18", "is_home": True, "pts": 105, **temporal(t_game, event_time=t_game, valid_from=t_game, known_at=t_game + timedelta(hours=3), basis="test", precision="exact")},
            {"record_id": "tgl_a", "source_id": sid, "game_id": "0022609999", "team_id": "A1", "season": 2027, "game_date": "2026-12-18", "is_home": False, "pts": 100, **temporal(t_game, event_time=t_game, valid_from=t_game, known_at=t_game + timedelta(hours=3), basis="test", precision="exact")},
        ],
    )
    con.close()

    bet = place_paper_bet(
        game_id="0022609999",
        exchange="kalshi",
        market="h2h",
        selection="home",
        fair_prob=0.65,
        price_prob=0.50,
        bankroll=10000.0,
        db_path=db_path,
        anchor_status="fresh",
        sides_zero_weight=False,
    )
    assert bet["approved"] is True

    # 12 hours after game_date -> PROVISIONAL settlement (home WON)
    t_prov = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    rec1 = reconcile_paper_settlements(db_path=db_path, as_of=t_prov)
    assert rec1["updated"] == 1
    assert rec1["restated"] == 0
    entries1 = paper_ledger_entries(db_path=db_path, as_of=t_prov)
    assert entries1[0]["settlement_state"] == "PROVISIONAL"
    assert entries1[0]["status"] == "WON"

    # Stat correction: away team actually won 106-105; reconcile >= 48h -> FINAL + restated=1
    con = db(db_path)
    con.execute("UPDATE team_game_logs SET pts = 106 WHERE record_id = 'tgl_a'")
    con.close()

    t_final = datetime(2026, 12, 20, 20, 0, tzinfo=timezone.utc)
    rec2 = reconcile_paper_settlements(db_path=db_path, as_of=t_final)
    assert rec2["updated"] == 1
    assert rec2["restated"] == 1

    con = db(db_path, read_only=True)
    payload_raw = con.execute("SELECT payload FROM fills LIMIT 1").fetchone()[0]
    con.close()
    payload = json.loads(payload_raw)
    assert payload["restated"] is True
    assert payload["settlement_state"] == "FINAL"
    assert payload["settlement_status"] == "LOST"
    assert payload["prior_settlement"]["settlement_status"] == "WON"
