"""Comprehensive tests for overtime pricing, clutch policy lookup, foul-out carryover,
props OT branch, risk OT stress cap, Gates 7a/7b/7c, and PIT leakage compliance.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_pred.clutch_policy import (
    DEFAULT_CLUTCH_DB_PATH,
    eval_clutch_replay_vs_brownian,
    lookup_clutch_state,
)
from nba_pred.live_engine import price_live_state
from nba_pred.monitors import run_leakage_and_drift_monitors
from nba_pred.overtime import (
    DiscreteContinuousMarginPMF,
    estimate_empirical_ot_points_pmf,
    fit_margin_pmf_model,
    load_margin_games_from_duckdb,
    ot_adjusted_win_prob,
    ot_calibration_by_bucket,
    tight_spread_under_calibration,
)
from nba_pred.props import apply_ot_minutes_branch
from nba_pred.risk import ot_scenario_joint_stress


# ---------------------------------------------------------------------------
# 1. Discrete-continuous margin PMF
# ---------------------------------------------------------------------------
def test_discrete_continuous_margin_pmf_sums_to_one_and_lifts_tight_p_ot():
    model = DiscreteContinuousMarginPMF()

    for mu in (-12.5, -5.0, -1.5, 0.0, 1.5, 5.0, 12.5):
        margins, probs = model.pmf(mu_margin=mu)
        assert margins.shape == probs.shape
        assert np.all(probs >= 0.0)
        assert math.isclose(float(probs.sum()), 1.0, abs_tol=1e-6)

    # Tight games should have higher P(OT) than naive continuous Gaussian
    for mu in (0.0, 1.0, -1.0, 2.0):
        p_ot = model.p_ot(mu)
        p_ot_naive = model.naive_gaussian_p_ot(mu)
        assert p_ot > p_ot_naive, f"Expected p_ot ({p_ot}) > naive ({p_ot_naive}) at mu={mu}"

    # Fitted model on real warehouse data also stays strictly normalized
    games_df = load_margin_games_from_duckdb()
    if len(games_df) >= 20:
        fitted = fit_margin_pmf_model(games_df)
        _, probs_fit = fitted.pmf(0.0)
        assert math.isclose(float(probs_fit.sum()), 1.0, abs_tol=1e-6)
        assert fitted.p_ot(0.0) > fitted.naive_gaussian_p_ot(0.0)


# ---------------------------------------------------------------------------
# 2. Empirical OT-points PMF & OT foul-state win probability
# ---------------------------------------------------------------------------
def test_empirical_ot_points_pmf_sums_to_one():
    res = estimate_empirical_ot_points_pmf()
    points_pmf = res["points_pmf"]
    assert isinstance(points_pmf, dict) and len(points_pmf) > 0
    vals = np.array(list(points_pmf.values()), dtype=float)
    assert np.all(vals >= 0.0)
    assert math.isclose(float(vals.sum()), 1.0, abs_tol=1e-6)
    assert res["ot1_added_points_mean"] > 10.0
    assert 0.0 <= res["ot2_share"] <= 0.5


def test_ot_adjusted_win_prob_foul_penalties():
    base = ot_adjusted_win_prob(pregame_mu_margin=0.0)
    assert math.isclose(base, 0.5, abs_tol=1e-4)

    # Home star fouled out drops home OT win probability
    home_out = ot_adjusted_win_prob(pregame_mu_margin=0.0, home_fouled_out_rapm=6.0)
    assert home_out < base

    # Away star fouled out raises home OT win probability symmetrically
    away_out = ot_adjusted_win_prob(pregame_mu_margin=0.0, away_fouled_out_rapm=6.0)
    assert away_out > base
    assert math.isclose(home_out + away_out, 1.0, abs_tol=1e-4)

    # Home 5-foul starters drop home OT win probability
    home_five = ot_adjusted_win_prob(pregame_mu_margin=0.0, home_five_foul_starters=2)
    assert home_five < base


# ---------------------------------------------------------------------------
# 3. Clutch policy asymmetry & O(1) lookup from DuckDB
# ---------------------------------------------------------------------------
def test_clutch_policy_asymmetry_and_o1_lookup():
    assert Path(DEFAULT_CLUTCH_DB_PATH).exists(), f"Missing {DEFAULT_CLUTCH_DB_PATH}"

    # Warm cache, then verify O(1) lookup speed and structure
    trail_3 = lookup_clutch_state(margin=-3, clock_sec=8, possession="home", fouls_to_give=0, ft_bucket=1)
    lead_3 = lookup_clutch_state(margin=3, clock_sec=8, possession="home", fouls_to_give=0, ft_bucket=1)
    assert trail_3 is not None and lead_3 is not None

    for key in ("p_home_win", "p_ot", "e_rem_total"):
        assert key in trail_3 and key in lead_3

    # Trailing by 3 WITH ball has substantially higher P(OT) than leading by 3 WITH ball
    assert trail_3["p_ot"] > lead_3["p_ot"] * 3.0
    assert trail_3["p_home_win"] < lead_3["p_home_win"]

    # O(1) latency check on cached lookups
    t0 = time.perf_counter()
    for _ in range(1000):
        _ = lookup_clutch_state(margin=-3, clock_sec=8, possession="home", fouls_to_give=0, ft_bucket=1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"1000 cached lookups took {elapsed_ms:.1f}ms"


# ---------------------------------------------------------------------------
# 4. Gates 7a, 7b, 7c
# ---------------------------------------------------------------------------
def test_gate_7a_ot_calibration_by_bucket():
    games_df = load_margin_games_from_duckdb()
    if len(games_df) >= 100:
        model = fit_margin_pmf_model(games_df)
        eval_df = games_df.copy()
        if "mu_margin" not in eval_df.columns:
            eval_df["mu_margin"] = 0.0
        eval_df["p_ot"] = eval_df["mu_margin"].map(lambda m: model.p_ot(float(m)))
    else:
        rng = np.random.default_rng(7)
        mu = rng.normal(0.0, 5.0, size=600)
        p_ot = np.clip(0.055 * np.exp(-0.03 * (mu**2)), 0.005, 0.25)
        eval_df = pd.DataFrame(
            {"mu_margin": mu, "p_ot": p_ot, "is_ot": (rng.random(600) < p_ot).astype(int)}
        )

    res = ot_calibration_by_bucket(eval_df, ot_col="is_ot", p_ot_col="p_ot", spread_col="mu_margin")
    assert "ece" in res and "max_bucket_ratio" in res and "passed" in res
    assert res["passed"] is True
    assert res["ece"] < 0.02
    assert res["max_bucket_ratio"] <= 2.0


def test_gate_7b_clutch_replay_beats_brownian():
    res = eval_clutch_replay_vs_brownian(n_states=200, seed=42)
    assert res["beats_brownian"] is True


def test_gate_7c_tight_spread_under_calibration():
    rng = np.random.default_rng(42)
    n = 500
    df = pd.DataFrame(
        {
            "mu_margin": rng.uniform(-3.5, 3.5, size=n),
            "p_under": np.full(n, 0.49),
            "went_under": (rng.random(n) < 0.49).astype(int),
            "is_ot": (rng.random(n) < 0.055).astype(int),
        }
    )
    res = tight_spread_under_calibration(df, tight_threshold=4.0)
    assert res["n_tight_games"] == n
    assert res["passed"] is True
    assert abs(res["under_bias"]) < 0.03


# ---------------------------------------------------------------------------
# 5. Live engine clutch safety & OT foul-out carryover
# ---------------------------------------------------------------------------
def test_live_engine_unknown_clutch_widens_and_disables_quote_safe():
    known = price_live_state(
        period=4,
        clock_seconds=150.0,
        home_score=98,
        away_score=100,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
        possession="home",
        fouls_to_give=1,
    )
    unknown_poss = price_live_state(
        period=4,
        clock_seconds=150.0,
        home_score=98,
        away_score=100,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
        possession=None,
        fouls_to_give=1,
    )
    unknown_ftg = price_live_state(
        period=4,
        clock_seconds=150.0,
        home_score=98,
        away_score=100,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
        possession="home",
        fouls_to_give=None,
    )

    assert known.quote_safe is True
    assert unknown_poss.quote_safe is False
    assert unknown_ftg.quote_safe is False
    assert (unknown_poss.home_ask_prob - unknown_poss.home_bid_prob) > (
        known.home_ask_prob - known.home_bid_prob
    )
    assert "ABSTAIN/WIDE" in unknown_poss.adverse_selection_note


def test_live_engine_dead_ball_only_inside_2m_q4():
    active = price_live_state(
        period=4,
        clock_seconds=60.0,
        home_score=100,
        away_score=100,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=False,
        possession="home",
        fouls_to_give=0,
    )
    dead = price_live_state(
        period=4,
        clock_seconds=60.0,
        home_score=100,
        away_score=100,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
        possession="dead",
        fouls_to_give=0,
    )
    assert active.quote_safe is False
    assert dead.quote_safe is True


def test_live_engine_ot_foul_out_carryover():
    q4_tied_clean = price_live_state(
        period=4,
        clock_seconds=0.0,
        home_score=105,
        away_score=105,
        pregame_mu_margin=1.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
    )
    q4_tied_fouled = price_live_state(
        period=4,
        clock_seconds=0.0,
        home_score=105,
        away_score=105,
        pregame_mu_margin=1.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
        home_fouled_out_rapm=6.0,
        home_five_foul_starters=1,
    )
    assert q4_tied_clean.fair_ot_prob == 1.0
    assert q4_tied_fouled.fair_home_win_prob < q4_tied_clean.fair_home_win_prob

    ot_clean = price_live_state(
        period=5,
        clock_seconds=120.0,
        home_score=110,
        away_score=110,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
    )
    ot_fouled = price_live_state(
        period=5,
        clock_seconds=120.0,
        home_score=110,
        away_score=110,
        pregame_mu_margin=0.0,
        pregame_mu_total=220.0,
        is_dead_ball_or_break=True,
        home_fouled_out_rapm=5.0,
    )
    assert ot_fouled.fair_home_win_prob < ot_clean.fair_home_win_prob


# ---------------------------------------------------------------------------
# 6. Props OT minutes branch & risk OT joint stress cap
# ---------------------------------------------------------------------------
def test_props_apply_ot_minutes_branch_lifts_starter_over_prob():
    no_ot = apply_ot_minutes_branch(base_mean=22.0, base_std=5.0, p_ot=0.0, is_starter=True, line=22.5)
    with_ot_starter = apply_ot_minutes_branch(base_mean=22.0, base_std=5.0, p_ot=0.10, is_starter=True, line=22.5)
    with_ot_bench = apply_ot_minutes_branch(base_mean=22.0, base_std=5.0, p_ot=0.10, is_starter=False, line=22.5)

    assert math.isclose(no_ot["p_over_mix"], no_ot["p_over_reg"], abs_tol=1e-9)
    assert with_ot_starter["p_over_mix"] > no_ot["p_over_mix"]
    assert with_ot_starter["over_lift"] > with_ot_bench["over_lift"]
    assert with_ot_starter["mean_mix"] > no_ot["mean_mix"]
    assert with_ot_starter["std_mix"] > no_ot["std_mix"]


def test_risk_ot_scenario_joint_stress_caps_oversized_over_basket():
    oversized = [
        {"stake_fraction": 0.02, "market": "totals", "selection": "Over 224.5"},
        {"stake_fraction": 0.02, "market": "player_pts", "selection": "Over 24.5"},
        {"stake_fraction": 0.015, "market": "player_pra", "selection": "Over 36.5"},
    ]
    res = ot_scenario_joint_stress(oversized, ot_cap=0.035)
    assert res["approved"] is False
    assert res["ot_scenario_exposure"] > res["ot_cap"]
    assert 0.0 < res["scale_factor"] < 1.0

    small_hedged = [
        {"stake_fraction": 0.01, "market": "totals", "selection": "Over 224.5"},
        {"stake_fraction": 0.01, "market": "totals", "selection": "Under 224.5"},
    ]
    res_ok = ot_scenario_joint_stress(small_hedged, ot_cap=0.035)
    assert res_ok["approved"] is True
    assert res_ok["scale_factor"] == 1.0


# ---------------------------------------------------------------------------
# 7. Zero known_at leakage violations in protected warehouse
# ---------------------------------------------------------------------------
def test_zero_known_at_leakage_violations():
    status = run_leakage_and_drift_monitors()
    scanner = status["leakage_scanner"]
    assert scanner["passed"] is True
    assert scanner["retrospective_rows_with_known_at"] == 0
    assert scanner["daily_odds_b2b_collisions"] == 0
    assert scanner["preseason_allstar_travel_links"] == 0


def test_fit_empirical_ot_points_pmf_from_df_em_deconvolution():
    from nba_pred.overtime import fit_empirical_ot_points_pmf_from_df

    rng = np.random.default_rng(7)
    n_reg, n_1ot, n_2ot = 1800, 88, 12
    mu = np.full(n_reg + n_1ot + n_2ot, 224.0)
    reg_tot = mu[:n_reg] + rng.normal(0.0, 18.0, size=n_reg)
    ot1_tot = mu[n_reg : n_reg + n_1ot] + rng.normal(0.0, 18.0, size=n_1ot) + rng.normal(20.4, 6.2, size=n_1ot)
    ot2_tot = mu[n_reg + n_1ot :] + rng.normal(0.0, 18.0, size=n_2ot) + rng.normal(38.0, 9.0, size=n_2ot)

    df = pd.DataFrame(
        {
            "total_pts": np.concatenate([reg_tot, ot1_tot, ot2_tot]),
            "is_ot": np.concatenate([np.zeros(n_reg, dtype=int), np.ones(n_1ot + n_2ot, dtype=int)]),
        }
    )
    pmf = fit_empirical_ot_points_pmf_from_df(df, mu_total_reg=mu, sigma_total_reg=18.0)
    assert 16.0 <= pmf["ot1_added_points_mean"] <= 25.0
    assert pmf["ot2_share"] <= 0.16
    assert math.isclose(sum(pmf["points_pmf"].values()), 1.0, abs_tol=1e-6)
