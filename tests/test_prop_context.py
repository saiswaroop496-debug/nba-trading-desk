"""Regression tests for real ASOF prop context, vacant minutes, bimodal detector, and Grimes PHI@LAL."""
from __future__ import annotations

import joblib
import numpy as np
import pytest

from nba_lab.core import DATA, ROOT
from nba_pred import props as props_mod
from nba_pred.prop_context import build_prop_context
from nba_pred.props import build_upcoming_player_snapshots, predict_prop_prob_over


def test_no_hardcoded_context():
    if not (DATA / "nba.duckdb").exists():
        pytest.skip("Warehouse not present")
    # Grimes on PHI @ LAL (opp=LAL) vs Tatum on MIA @ BOS (opp=MIA)
    ctx_phi = build_prop_context("0022600012", "1629656")
    ctx_bos = build_prop_context("0022600011", "1628369")
    assert ctx_phi["opp_def_rating_ema10"] != ctx_bos["opp_def_rating_ema10"]
    assert ctx_phi["expected_game_pace"] != ctx_bos["expected_game_pace"]
    assert ctx_phi["opp_def_rating_ema10"] != 113.0
    assert ctx_bos["opp_def_rating_ema10"] != 113.0


def test_vacant_minutes_nonzero_when_star_out():
    if not (DATA / "nba.duckdb").exists():
        pytest.skip("Warehouse not present")
    ctx_phi = build_prop_context("0022600012", "1629656")
    assert ctx_phi["delta_vacant_minutes"] != 0.0, f"Expected nonzero vacant minutes, got {ctx_phi}"


def test_bimodal_called(monkeypatch):
    bundle_path = ROOT / "models" / "nba_desk_bundle.joblib"
    if not (DATA / "nba.duckdb").exists() or not bundle_path.exists():
        pytest.skip("Warehouse/bundle not present")
    called = {"count": 0}
    orig = props_mod.detect_bimodal_role

    def _spy(*args, **kwargs):
        called["count"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(props_mod, "detect_bimodal_role", _spy)
    ctx = build_prop_context("0022600012", "1629656")
    snaps = build_upcoming_player_snapshots(
        ["1629656"],
        as_of_date=ctx["game_date"],
        is_home=ctx["is_home"],
        opp_def_rating_ema10=ctx["opp_def_rating_ema10"],
        expected_game_pace=ctx["expected_game_pace"],
        expected_team_ortg=ctx["expected_team_ortg"],
        rest_hours=ctx["rest_hours"],
        is_b2b=ctx["is_b2b"],
        delta_vacant_minutes=ctx["delta_vacant_minutes"],
        is_playoff=ctx["is_playoff"],
        min_season=2025,
    )
    bundle = joblib.load(bundle_path)
    out = predict_prop_prob_over(bundle["props_models"]["pts"], snaps, 17.5, target="pts")
    assert called["count"] >= 1
    assert 0.01 <= out["p_over"] <= 0.99


def test_grimes_regression():
    bundle_path = ROOT / "models" / "nba_desk_bundle.joblib"
    if not (DATA / "nba.duckdb").exists() or not bundle_path.exists():
        pytest.skip("Warehouse/bundle not present")
    from nba_lab.core import db

    ctx = build_prop_context("0022600012", "1629656")
    con = db(DATA / "nba.duckdb", read_only=True)
    try:
        recent = con.execute(
            """
            SELECT game_date, min, pts, reb, ast
            FROM player_game_logs
            WHERE player_id = '1629656' AND game_date < ?::DATE AND min > 0
            ORDER BY game_date DESC LIMIT 12
            """,
            [ctx["game_date"]],
        ).df().sort_values("game_date")
    finally:
        con.close()

    snaps = build_upcoming_player_snapshots(
        ["1629656"],
        as_of_date=ctx["game_date"],
        is_home=ctx["is_home"],
        opp_def_rating_ema10=ctx["opp_def_rating_ema10"],
        expected_game_pace=ctx["expected_game_pace"],
        expected_team_ortg=ctx["expected_team_ortg"],
        rest_hours=ctx["rest_hours"],
        is_b2b=ctx["is_b2b"],
        delta_vacant_minutes=ctx["delta_vacant_minutes"],
        is_playoff=ctx["is_playoff"],
        min_season=2025,
    )
    bundle = joblib.load(bundle_path)
    res = predict_prop_prob_over(bundle["props_models"]["pts"], snaps, 17.5, recent_logs=recent, target="pts")
    assert res["p_over"] > 0.162, f"Expected Grimes P(over 17.5) > 0.162 with real context, got {res}"
