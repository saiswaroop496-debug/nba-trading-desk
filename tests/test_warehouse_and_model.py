"""Contract, warehouse-integrity, leakage, OT-mixture, and exchange-risk tests."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from collectors.kaggle_odds import parse_frame
from collectors.odds_api import flatten, infer_period
from collectors.pbp_archive import clock
from nba_lab.core import DATA, db, insert, record_id, temporal
from nba_lab.reference import haversine_km, resolve_team_id, resolve_venue_geo
from nba_pred.elasticity import compute_with_without_elasticity
from nba_pred.live_engine import price_live_state
from nba_pred.market import devig_power, exchange_ev_effective
from nba_pred.meta import linear_opinion_pool_pmf
from nba_pred.models import CalibratedClassifierBase, FUNDAMENTAL_FEATURES, M1RatingsMixtureModel
from nba_pred.monitors import run_leakage_and_drift_monitors
from nba_pred.risk import fractional_kelly_exchange
from nba_pred.simulator import build_player_prop_pmf, simulate_game_possessions
from nba_pred.timesfm_primitives import (
    DEFAULT_QUANTILES,
    PooledXRegQuantileForecaster,
    fix_quantile_crossing,
    flip_game_features,
    infer_nonnegative_quantiles,
    quantiles_to_mean,
    quantiles_to_prob_over,
)

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_unknown_knowledge_is_not_ingestion():
    x = temporal(T, valid_from="2024-01-01")
    assert x["known_at"] is None and x["ingested_at"] is not None
    assert x["knowledge_basis"] == "unknown_backfill"


def test_natural_key_idempotency_across_sources(tmp_path):
    con = db(tmp_path / "test.duckdb")
    r1 = dict(
        record_id=record_id("kaggle_nba_betting", "2024-01-01:bos:ny", "h2h", "home"),
        source_id="src_hash_1",
        game_key="2024-01-01:bos:ny",
        game_date="2024-01-01",
        provider="p",
        market="h2h",
        selection="home",
        price_role="daily_unknown",
        decimal_price=1.9,
        payload=None,
        **temporal(T),
    )
    r2 = dict(r1, source_id="src_hash_2", decimal_price=1.92)
    assert insert(con, "daily_odds", [r1]) == 1
    assert insert(con, "daily_odds", [r2]) == 1
    assert con.execute("SELECT COUNT(*) FROM daily_odds").fetchone()[0] == 1
    con.close()


def test_kaggle_resolves_team_ids_and_no_fake_juice():
    df = pd.DataFrame(
        [
            dict(
                date="2024-01-01",
                home="bos",
                away="ny",
                whos_favored="home",
                spread=5.5,
                total=220.5,
                moneyline_home=-200,
                moneyline_away=170,
                h2_spread=3,
                h2_total=110,
                id_spread=1,
                id_total=0,
            )
        ]
    )
    rows = parse_frame(df, "s", T)
    assert rows[0]["home_team"] == "1610612738"
    assert rows[0]["away_team"] == "1610612752"
    spreads = [r for r in rows if r["market"] == "spreads"]
    assert all(r["decimal_price"] is None for r in spreads)
    assert all(r["known_at"] is None for r in rows)


def test_reference_geo_and_crosswalk():
    assert resolve_team_id("GS") == "1610612744"
    assert resolve_team_id("New York Knicks") == "1610612752"
    assert resolve_team_id("L.A. Lakers") == "1610612747"
    assert resolve_team_id("L.A. Clippers") == "1610612746"
    lat, lon, alt, tz = resolve_venue_geo("Ball Arena")
    assert alt == 1609.0 and tz == "America/Denver"
    assert haversine_km(42.3662, -71.0621, 39.7487, -105.0077) > 2500.0


def test_ot_mixture_tail_exceeds_naive_gaussian():
    m1 = M1RatingsMixtureModel()
    mu_reg = np.array([220.0])
    p_ot = np.array([0.08])
    mu_exp = mu_reg + p_ot * m1.ot1_pts_mean
    for line in (245.5, 255.5, 265.5):
        pmix = m1.prob_over_mixture(mu_reg, p_ot, np.array([line]))[0]
        pgau = m1.prob_over_gaussian(mu_exp, np.array([line]))[0]
        assert pmix > pgau


def test_linear_opinion_pool_preserves_bimodality():
    p1 = np.array([0.1, 0.7, 0.1, 0.1])
    p2 = np.array([0.1, 0.1, 0.2, 0.6])
    mix = linear_opinion_pool_pmf([p1, p2], np.array([0.5, 0.5]))
    assert np.isclose(mix.sum(), 1.0)
    assert mix[1] > mix[2] and mix[3] > mix[2]


def test_power_devig_and_exchange_kelly_caps():
    p1, p2 = devig_power(0.524, 0.524)
    assert np.isclose(p1 + p2, 1.0, atol=1e-5)
    assert exchange_ev_effective(0.58, 0.50, commission_rate=0.015) > 0.05
    assert exchange_ev_effective(0.58, 0.50, fill_prob=0.0, adverse_selection=0.02) == 0.0
    dec_clean = fractional_kelly_exchange(0.60, 0.50, adverse_selection=0.0)
    dec_adv = fractional_kelly_exchange(0.60, 0.50, adverse_selection=0.03)
    assert dec_adv.full_kelly < dec_clean.full_kelly
    dec = fractional_kelly_exchange(0.60, 0.50, same_game_used=0.02, same_game_cap=0.025)
    assert dec.approved and dec.stake_fraction <= 0.005 + 1e-9
    stopped = fractional_kelly_exchange(0.70, 0.50, current_drawdown=0.15, max_drawdown_stop=0.12)
    assert not stopped.approved


def test_simulator_and_live_pricer():
    sim = simulate_game_possessions(1.13, 1.13, 99.0, n_sims=4000, seed=1)
    assert 0.03 < sim.prob_ot() < 0.09
    assert 10.5 < float(np.std(sim.margin)) < 16.0
    props = build_player_prop_pmf(32.0, 0.70, 0.20, 0.15, 0.08, 0.07, sim, is_home=True)
    assert props["pts"].mean() > 15.0
    live = price_live_state(period=4, clock_seconds=60.0, home_score=100, away_score=100, pregame_mu_margin=0.0, pregame_mu_total=220.0, is_dead_ball_or_break=True, possession="dead", fouls_to_give=0)
    assert live.quote_safe and live.fair_ot_prob > 0.10
    # Continuous near 2-min mark & exact 1.0 at clock=0 tied
    p_above = price_live_state(period=4, clock_seconds=122.0, home_score=100, away_score=100, pregame_mu_margin=0.0, pregame_mu_total=220.0).fair_ot_prob
    p_below = price_live_state(period=4, clock_seconds=118.0, home_score=100, away_score=100, pregame_mu_margin=0.0, pregame_mu_total=220.0).fair_ot_prob
    assert abs(p_below - p_above) < 0.03
    p_tie_end = price_live_state(period=4, clock_seconds=0.0, home_score=100, away_score=100, pregame_mu_margin=4.0, pregame_mu_total=220.0)
    assert p_tie_end.fair_ot_prob == 1.0 and p_tie_end.fair_home_win_prob > 0.52


def test_clock_and_odds_api_helpers():
    assert clock("12:00") == 720
    assert infer_period("player_points_alternate") == "full_game"
    payload = [{"id": "e", "home_team": "BOS", "away_team": "NY", "commence_time": "2024-01-01T00:00:00Z", "bookmakers": [{"key": "b", "last_update": "2024-01-01T00:00:00Z", "markets": [{"key": "totals_q1", "last_update": "2024-01-01T00:00:01Z", "outcomes": [{"name": "Over", "point": 55.5, "price": 1.91}]}]}]}]
    rows = flatten(payload, T, T, "s")
    assert rows[0]["period"] == "q1" and rows[0]["known_at"] is not None


def test_populated_warehouse_integrity():
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        pytest.skip("Run bootstrap first")
    con = db(db_path, read_only=True)
    assert con.execute("SELECT COUNT(*) FROM dim_teams").fetchone()[0] == 30
    assert con.execute("SELECT COUNT(*) FROM daily_odds WHERE known_at IS NOT NULL").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM team_game_logs WHERE known_at IS NOT NULL").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM travel_context WHERE known_at IS NULL").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM lineup_intervals WHERE len(home_player_ids) != 5 OR len(away_player_ids) != 5").fetchone()[0] == 0
    con.close()
    mon = run_leakage_and_drift_monitors(db_path)
    assert mon["leakage_scanner"]["passed"] is True
    # Verify with/without elasticity runs cleanly on real OKC logs
    el = compute_with_without_elasticity(team_id="1610612760", absent_player_ids=["1628983"], before_date="2026-12-01")
    assert not el.empty and "est_pts_delta" in el.columns


def test_timesfm_quantile_monotonicity_and_cdf():
    crossed = np.array([[-2.0, 12.0, 10.0, 14.0, 15.0, 16.5, 19.0, 18.0, 25.0]])
    fixed = infer_nonnegative_quantiles(fix_quantile_crossing(crossed), is_positive=True)
    assert np.all(fixed >= 0.0)
    assert np.all(np.diff(fixed[0]) >= 0.0)
    assert np.isclose(quantiles_to_mean(fixed)[0], float(np.mean(fixed[0])))
    p_low = quantiles_to_prob_over(fixed, np.array([5.0]))[0]
    p_mid = quantiles_to_prob_over(fixed, np.array([15.0]))[0]
    p_hi = quantiles_to_prob_over(fixed, np.array([25.0]))[0]
    assert 0.01 <= p_hi < p_mid < p_low <= 0.99
    assert np.isclose(p_mid, 0.5, atol=1e-6)


def test_timesfm_symmetric_flip_invariance():
    rng = np.random.default_rng(7)
    n = 180
    df = pd.DataFrame({c: rng.normal(0.0, 1.0, size=n) for c in FUNDAMENTAL_FEATURES})
    df["expected_pace"] = 99.0 + rng.normal(0.0, 2.0, size=n)
    df["expected_home_ortg"] = 113.0 + rng.normal(0.0, 2.0, size=n)
    df["expected_away_ortg"] = 113.0 + rng.normal(0.0, 2.0, size=n)
    df["neutral_site"] = True
    df["is_ot"] = 0
    margin = 2.0 * df["elo_diff"] + 3.0 * df["net_rtg_diff_10"] + rng.normal(0.0, 8.0, size=n)
    df["home_margin"] = margin
    df["total_pts"] = 224.0 + 1.5 * (df["expected_pace"] - 99.0) + rng.normal(0.0, 10.0, size=n)
    df["home_win"] = (margin > 0).astype(int)

    m1 = M1RatingsMixtureModel(symmetric_flip=True).fit(df)
    p1 = m1.predict_params(df)
    p1_flip = m1.predict_params(flip_game_features(df))
    assert np.allclose(p1["mu_margin"].to_numpy(), -p1_flip["mu_margin"].to_numpy(), atol=1e-6)
    assert np.allclose(p1["mu_total_reg"].to_numpy(), p1_flip["mu_total_reg"].to_numpy(), atol=1e-6)
    assert np.allclose(p1["p_home"].to_numpy() + p1_flip["p_home"].to_numpy(), 1.0, atol=1e-6)

    m3 = CalibratedClassifierBase(kind="lgbm", calibration="none", symmetric_flip=True).fit(df, "home_win")
    prob = m3.predict_proba(df)
    prob_flip = m3.predict_proba(flip_game_features(df))
    assert np.allclose(prob + prob_flip, 1.0, atol=1e-6)


def test_pooled_xreg_quantile_forecaster():
    rng = np.random.default_rng(11)
    n = 600
    pts_ema = rng.uniform(10.0, 30.0, size=n)
    delta_vac = rng.uniform(-5.0, 20.0, size=n)
    is_home = rng.integers(0, 2, size=n).astype(float)
    y = np.maximum(0.0, pts_ema + 0.18 * delta_vac + 0.8 * is_home + rng.normal(0.0, 4.5, size=n))
    df = pd.DataFrame({
        "pts": y,
        "pts_ema": pts_ema,
        "delta_vacant_minutes": delta_vac,
        "is_home_num": is_home,
    })
    m = PooledXRegQuantileForecaster(
        target_col="pts",
        ema_col="pts_ema",
        xreg_cols=["is_home_num", "delta_vacant_minutes"],
        feature_cols=["pts_ema", "is_home_num", "delta_vacant_minutes"],
        n_estimators=40,
        min_child_samples=25,
    ).fit(df)
    q_lgb, q_emp = m.predict_quantiles(df.iloc[:10])
    assert q_lgb.shape == (10, len(DEFAULT_QUANTILES)) and q_emp.shape == (10, len(DEFAULT_QUANTILES))
    assert np.all(q_lgb >= 0.0) and np.all(np.diff(q_lgb, axis=1) >= -1e-9)
    test_lo = pd.DataFrame({"pts_ema": [20.0], "is_home_num": [0.0], "delta_vacant_minutes": [0.0]})
    test_hi = pd.DataFrame({"pts_ema": [20.0], "is_home_num": [1.0], "delta_vacant_minutes": [18.0]})
    assert m.predict_prob_over(test_hi, np.array([20.5]))[0] > m.predict_prob_over(test_lo, np.array([20.5]))[0]
    summ = m.predict_summary(test_hi)
    assert list(summ.columns) == ["mean", "q10", "q50", "q90"]
    assert summ["q10"].iloc[0] <= summ["q50"].iloc[0] <= summ["q90"].iloc[0]
