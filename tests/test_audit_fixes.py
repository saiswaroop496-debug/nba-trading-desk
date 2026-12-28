"""Regression tests for multi-sector audit fixes (normalization, symmetry, fees, guards, devig, lambda scaling)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from nba_lab.reference import normalize_player_name
from nba_pred.live_engine import price_live_state
from nba_pred.paper import _compute_bet_settlement
from nba_pred.risk import _infer_is_over, fractional_kelly_exchange
from nba_pred.safety_guards import bet_guard
from nba_pred.server import DevigRequest, api_devig, api_players
from scripts.totals_vs_pinnacle_benchmark import _fit_lambda_test


def test_normalize_player_name_diacritics_suffixes_and_aliases():
    assert normalize_player_name("Jokic, Nikola") == normalize_player_name("Nikola Jokić") == "nikola jokic"
    assert normalize_player_name("Doncic, Luka") == normalize_player_name("Luka Dončić") == "luka doncic"
    assert normalize_player_name("Portis, Bobby") == normalize_player_name("Bobby Portis Jr.") == "bobby portis"
    assert normalize_player_name("Shannon Jr., Terrence") == "terrence shannon"
    assert normalize_player_name("Sarr, Alexandre") == normalize_player_name("Alex Sarr") == "alex sarr"


def test_live_engine_tie_symmetry_and_clock_clamping():
    q4_tie = price_live_state(
        period=4,
        clock_seconds=185.0,
        home_score=95,
        away_score=95,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
    )
    ot_tie = price_live_state(
        period=5,
        clock_seconds=120.0,
        home_score=110,
        away_score=110,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
    )
    assert math.isclose(q4_tie.fair_home_win_prob, 0.5, abs_tol=1e-4)
    assert math.isclose(ot_tie.fair_home_win_prob, 0.5, abs_tol=1e-4)

    # Negative clock in Q3 must clamp to 0:00 of Q3 (12.0 min rem), not add time or crash
    q3_neg = price_live_state(
        period=3,
        clock_seconds=-15.0,
        home_score=80,
        away_score=80,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
    )
    q3_zero = price_live_state(
        period=3,
        clock_seconds=0.0,
        home_score=80,
        away_score=80,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
    )
    assert q3_neg.fair_home_win_prob == q3_zero.fair_home_win_prob


def test_risk_nan_safety_thunder_regex_and_per_contract_fee():
    bad = fractional_kelly_exchange(float("nan"), 0.50)
    assert bad.approved is False
    bad_draw = fractional_kelly_exchange(0.70, 0.50, current_drawdown=float("nan"))
    assert bad_draw.approved is False
    assert _infer_is_over("Oklahoma City Thunder") is None
    assert _infer_is_over("Over 224.5") is True
    assert _infer_is_over("Under 224.5") is False

    # Kalshi taker fee at q=0.90, p=0.905: true EV = 0.005 - 0.07*0.90*0.10 = -0.0013 < 0 -> rejected
    dec = fractional_kelly_exchange(0.905, 0.90, fee_per_contract=0.07 * 0.90 * 0.10, min_ev=0.0)
    assert dec.ev_effective < 0.0 and dec.approved is False


def test_paper_settlement_push_and_venue_fee_respect():
    st_push, pnl_push = _compute_bet_settlement("totals", "over", 220.0, 100.0, 1.91, 110, 110)
    assert st_push == "PUSH" and pnl_push == 0.0

    _, pnl_poly = _compute_bet_settlement("h2h", "home", None, 150.0, 1.6393, 110, 100, exchange="polymarket")
    _, pnl_kalshi = _compute_bet_settlement("h2h", "home", None, 150.0, 1.6393, 110, 100, exchange="kalshi")
    assert pnl_poly is not None and pnl_kalshi is not None
    assert pnl_poly > pnl_kalshi

    st_unsup, pnl_unsup = _compute_bet_settlement("exotic_prop", "foo", 1.5, 50.0, 1.90, 110, 100)
    assert st_unsup == "UNSUPPORTED_MARKET" and pnl_unsup is None


def test_safety_guards_tighter_aliases():
    assert bet_guard("money_line", anchor_status="fresh", sides_zero_weight=True)["allowed"] is False
    assert bet_guard("1x2", anchor_status="fresh", sides_zero_weight=True)["allowed"] is False
    assert bet_guard("alt_random_market", anchor_status="absent", sides_zero_weight=True)["allowed"] is True
    assert bet_guard("alt_total", anchor_status="absent", sides_zero_weight=True)["allowed"] is True


def test_devig_zero_american_returns_400_and_player_search_diacritics():
    with pytest.raises(HTTPException) as exc:
        api_devig(DevigRequest(american_a=0.0, american_b=-110.0))
    assert exc.value.status_code == 400

    res = api_players(q="jokic", min_season=2025, limit=10)
    if res:
        assert any("jok" in r["player_name"].lower() for r in res)


def test_lambda_test_scales_penalty_by_sample_size():
    rng = np.random.default_rng(123)
    n = 400
    pp = np.full(n, 0.50)
    pm = np.full(n, 0.65)
    y = (rng.random(n) < 0.65).astype(float)
    df = pd.DataFrame({
        "game_id": [f"G{i // 2}" for i in range(n)],
        "y_over": y,
        "model_p_over": pm,
        "pin_p_over": pp,
    })
    out = _fit_lambda_test(df, l2_reg=1.0, n_boot=50, seed=1)
    assert out["lambda_hat"] is not None and out["lambda_hat"] > 0.5
