"""Tests for daily prediction archival, real-quote RL trajectory training, and safe online calibrator."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from nba_lab.core import db, insert, record_id, temporal
from nba_pred.rl_timing import MIN_REAL_PATHS, SHADOW_ONLY
from nba_pred.self_improve import (
    apply_online_calibrator,
    archive_slate_predictions,
    extract_real_quote_trajectories,
    settle_archived_predictions,
    train_rl_timing_from_warehouse,
)


def test_archive_and_settle_predictions(tmp_path: Path):
    db_path = tmp_path / "si_test.duckdb"
    con = db(db_path)
    t = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    try:
        insert(
            con,
            "games",
            [
                {
                    "record_id": record_id("game", "G1"),
                    "source_id": "test",
                    "game_id": "G1",
                    "season": 2027,
                    "game_type": "regular_season",
                    "game_date": "2026-12-26",
                    "home_team_id": "1610612747",
                    "away_team_id": "1610612738",
                    "scheduled_start": "2026-12-26T23:00:00Z",
                    "payload": None,
                    **temporal(t, basis="test", precision="day"),
                }
            ],
        )
        insert(
            con,
            "team_game_logs",
            [
                {
                    "record_id": record_id("tgl", "G1", "1610612747"),
                    "source_id": "test",
                    "game_id": "G1",
                    "team_id": "1610612747",
                    "season": 2027,
                    "game_date": "2026-12-26",
                    "is_home": True,
                    "pts": 114,
                    "min": 240.0,
                    "payload": None,
                    **temporal(t, basis="test", precision="day"),
                },
                {
                    "record_id": record_id("tgl", "G1", "1610612738"),
                    "source_id": "test",
                    "game_id": "G1",
                    "team_id": "1610612738",
                    "season": 2027,
                    "game_date": "2026-12-26",
                    "is_home": False,
                    "pts": 108,
                    "min": 240.0,
                    "payload": None,
                    **temporal(t, basis="test", precision="day"),
                },
            ],
        )
    finally:
        con.close()

    arch = archive_slate_predictions(
        [{"game_id": "G1", "game_date": "2026-12-26", "home_abbr": "LAL", "away_abbr": "BOS", "meta_p_home": 0.64}],
        db_path=db_path,
    )
    assert arch["archived"] == 1
    settle = settle_archived_predictions(db_path=db_path)
    assert settle["settled_now"] == 1
    assert settle["total_settled"] == 1
    assert settle["winner_acc"] == 1.0


def test_real_quote_trajectories_and_rl_threshold(tmp_path: Path):
    db_path = tmp_path / "rl_test.duckdb"
    con = db(db_path)
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    try:
        rows = []
        # Create 220 real multi-step trajectories across distinct selections/lines
        for idx in range(220):
            for step in range(3):
                ts = t0 + timedelta(minutes=step * 30)
                rows.append(
                    {
                        "record_id": record_id("mq", idx, step),
                        "source_id": "oddspapi",
                        "provider_event_id": f"ev_{idx // 10}",
                        "game_id": f"G_{idx // 10}",
                        "bookmaker": "1xbet",
                        "market": "player_points",
                        "period": "full_game",
                        "selection": f"P_{idx}_over",
                        "line": 20.5 + (idx % 5),
                        "decimal_price": 1.85 + 0.03 * step,
                        "observed_at": ts,
                        "payload": None,
                        **temporal(ts, event_time=ts, valid_from=ts, known_at=ts, basis="test", precision="second"),
                    }
                )
        insert(con, "market_quotes", rows)
    finally:
        con.close()

    paths = extract_real_quote_trajectories(db_path=db_path)
    assert len(paths) == 220
    assert all(step["is_synthetic"] is False for p in paths for step in p)

    policy_file = tmp_path / "rl_policy.json"
    res = train_rl_timing_from_warehouse(db_path=db_path, policy_path=policy_file)
    assert res["shadow_only"] is SHADOW_ONLY is True
    assert res["min_paths"] == MIN_REAL_PATHS
    assert policy_file.exists()


def test_apply_online_calibrator_respects_active_flag():
    assert apply_online_calibrator(0.62, {"active": False, "slope": 2.0, "intercept": 1.0}) == 0.62
    cal_p = apply_online_calibrator(0.62, {"active": True, "slope": 1.0, "intercept": 0.0})
    assert abs(cal_p - 0.62) < 1e-6
    assert apply_online_calibrator(0.62, {"active": True, "bundle_hash": "old", "slope": 2.5, "intercept": 0.0}, bundle_hash="new") == 0.62


def test_extract_real_quote_trajectories_no_us_ns_close_leak(tmp_path: Path):
    db_path = tmp_path / "causal_traj.duckdb"
    con = db(db_path)
    t0 = datetime(2026, 12, 26, 10, 0, tzinfo=timezone.utc)
    try:
        rows = [
            # Pinnacle open at 10:00 (0.50) and Pinnacle close at 12:00 (0.75)
            {
                "record_id": record_id("mq", "pin1"),
                "source_id": "oddspapi",
                "provider_event_id": "ev_c1",
                "game_id": "GC1",
                "bookmaker": "pinnacle",
                "market": "h2h",
                "period": "full_game",
                "selection": "home",
                "line": None,
                "decimal_price": 2.00,  # 0.50
                "observed_at": t0,
                "payload": None,
                **temporal(t0, event_time=t0, valid_from=t0, known_at=t0, basis="test", precision="second"),
            },
            {
                "record_id": record_id("mq", "pin2"),
                "source_id": "oddspapi",
                "provider_event_id": "ev_c1",
                "game_id": "GC1",
                "bookmaker": "pinnacle",
                "market": "h2h",
                "period": "full_game",
                "selection": "home",
                "line": None,
                "decimal_price": 1.3333,  # ~0.75 FUTURE CLOSE
                "observed_at": t0 + timedelta(hours=2),
                "payload": None,
                **temporal(t0 + timedelta(hours=2), event_time=t0 + timedelta(hours=2), valid_from=t0 + timedelta(hours=2), known_at=t0 + timedelta(hours=2), basis="test", precision="second"),
            },
            # 1xbet observations at 10:30 (before pin2!) and 12:15 (after pin2)
            {
                "record_id": record_id("mq", "xb1"),
                "source_id": "oddspapi",
                "provider_event_id": "ev_c1",
                "game_id": "GC1",
                "bookmaker": "1xbet",
                "market": "h2h",
                "period": "full_game",
                "selection": "home",
                "line": None,
                "decimal_price": 1.923077,  # ~0.52
                "observed_at": t0 + timedelta(minutes=30),
                "payload": None,
                **temporal(t0 + timedelta(minutes=30), event_time=t0 + timedelta(minutes=30), valid_from=t0 + timedelta(minutes=30), known_at=t0 + timedelta(minutes=30), basis="test", precision="second"),
            },
            {
                "record_id": record_id("mq", "xb2"),
                "source_id": "oddspapi",
                "provider_event_id": "ev_c1",
                "game_id": "GC1",
                "bookmaker": "1xbet",
                "market": "h2h",
                "period": "full_game",
                "selection": "home",
                "line": None,
                "decimal_price": 1.923077,  # ~0.52
                "observed_at": t0 + timedelta(hours=2, minutes=15),
                "payload": None,
                **temporal(t0 + timedelta(hours=2, minutes=15), event_time=t0 + timedelta(hours=2, minutes=15), valid_from=t0 + timedelta(hours=2, minutes=15), known_at=t0 + timedelta(hours=2, minutes=15), basis="test", precision="second"),
            },
        ]
        insert(con, "market_quotes", rows)
    finally:
        con.close()

    paths = extract_real_quote_trajectories(db_path=db_path)
    xb_paths = [p for p in paths if abs(p[0]["exec_price_prob"] - 0.52) < 0.01]
    assert len(xb_paths) == 1
    # At t=10:30, only Pinnacle 10:00 (0.50) was observable -> causal edge = 0.50 - 0.52 = -0.02 (NOT close 0.75!)
    assert abs(xb_paths[0][0]["edge"] - (-0.02)) < 0.005


def test_settle_archived_predictions_detects_game_minutes_ot(tmp_path: Path):
    db_path = tmp_path / "ot_arch.duckdb"
    con = db(db_path)
    t = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    try:
        insert(
            con,
            "games",
            [
                {
                    "record_id": record_id("game", "GOT"),
                    "source_id": "test",
                    "game_id": "GOT",
                    "season": 2027,
                    "game_date": "2026-12-26",
                    "home_team_id": "1610612747",
                    "away_team_id": "1610612738",
                    "scheduled_start": "2026-12-26T23:00:00Z",
                    **temporal(t, basis="test", precision="day"),
                }
            ],
        )
        insert(
            con,
            "team_game_logs",
            [
                {"record_id": record_id("tgl", "GOT", "H"), "source_id": "test", "game_id": "GOT", "team_id": "1610612747", "season": 2027, "game_date": "2026-12-26", "is_home": True, "pts": 122, "min": 53.0, **temporal(t, basis="test", precision="day")},
                {"record_id": record_id("tgl", "GOT", "A"), "source_id": "test", "game_id": "GOT", "team_id": "1610612738", "season": 2027, "game_date": "2026-12-26", "is_home": False, "pts": 119, "min": 53.0, **temporal(t, basis="test", precision="day")},
            ],
        )
    finally:
        con.close()

    archive_slate_predictions([{"game_id": "GOT", "game_date": "2026-12-26", "home_abbr": "LAL", "away_abbr": "BOS", "meta_p_home": 0.55}], db_path=db_path)
    settle_archived_predictions(db_path=db_path)
    con = db(db_path, read_only=True)
    try:
        is_ot = con.execute("SELECT actual_is_ot FROM prediction_archive WHERE game_id = 'GOT'").fetchone()[0]
    finally:
        con.close()
    assert is_ot is True
