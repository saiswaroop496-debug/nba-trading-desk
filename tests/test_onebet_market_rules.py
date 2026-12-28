"""Tests for 1xBet settlement-convention registry, logger guard, and regulation totals."""
from __future__ import annotations

import duckdb
import numpy as np
import pytest

from collectors.onebet_odds_logger import add as log_onebet_odd
from nba_pred.models import M1RatingsMixtureModel
from nba_pred.onebet_market_rules import (
    INCLUDES_OT,
    REG_ONLY,
    UNKNOWN,
    assert_rule_known,
    draw_prob_regular_time,
    model_prob_for_market,
    resolve_rule,
)
from nba_pred.overtime import DiscreteContinuousMarginPMF


def test_resolve_and_assert_rule_fail_closed():
    assert resolve_rule("player_points") == INCLUDES_OT
    assert resolve_rule("  1X2_Regular_Time ") == REG_ONLY
    assert resolve_rule("mystery_market") == UNKNOWN

    assert assert_rule_known("total") == INCLUDES_OT
    assert assert_rule_known("total_regular_time") == REG_ONLY
    with pytest.raises(PermissionError, match="UNKNOWN_SETTLEMENT_RULE"):
        assert_rule_known("mystery_market")


def test_model_prob_for_market_requires_both_and_selects_period():
    assert model_prob_for_market("total", p_reg=0.4913, p_with_ot=0.5102) == pytest.approx(0.5102)
    assert model_prob_for_market("total_regular_time", p_reg=0.4913, p_with_ot=0.5102) == pytest.approx(0.4913)

    with pytest.raises(ValueError, match="both regulation-only and with-OT"):
        model_prob_for_market("total_regular_time", p_reg=None, p_with_ot=0.5102)
    with pytest.raises(ValueError, match="both regulation-only and with-OT"):
        model_prob_for_market("total", p_reg=0.4913, p_with_ot=None)
    with pytest.raises(PermissionError, match="UNKNOWN_SETTLEMENT_RULE"):
        model_prob_for_market("unknown_mkt", p_reg=0.5, p_with_ot=0.5)


def test_draw_prob_regular_time_matches_margin_pmf_p_ot():
    pmf = DiscreteContinuousMarginPMF()
    expected = pmf.p_ot(-3.5, sigma_margin=13.8, spread=-3.5)
    assert draw_prob_regular_time(pmf, mu_margin=-3.5, sigma_margin=13.8, spread=-3.5) == pytest.approx(expected)


def test_prob_over_regulation_excludes_ot_branch():
    m = M1RatingsMixtureModel(sigma_total_reg=18.0)
    mu_reg = np.array([224.0])
    p_ot = np.array([0.055])
    line = np.array([224.5])

    p_reg = float(m.prob_over_regulation(mu_reg, line)[0])
    p_mix = float(m.prob_over_mixture(mu_reg, p_ot, line)[0])
    assert 0.0 < p_reg < p_mix < 1.0


def test_onebet_odds_logger_blocks_unknown_and_migrates_existing_db(tmp_path):
    db_file = tmp_path / "test_onebet.duckdb"
    # Simulate legacy 15-column table before settlement_rule existed.
    con = duckdb.connect(str(db_file))
    con.execute(
        """CREATE TABLE onebet_odds(
            record_id TEXT PRIMARY KEY, known_at TIMESTAMPTZ, match_text TEXT, game_id TEXT,
            market TEXT, selection TEXT, line DOUBLE, decimal_odds DOUBLE,
            model_fair_prob DOUBLE, ev_pct DOUBLE, decision TEXT, stake_inr INTEGER,
            source TEXT, settled BOOLEAN, result TEXT)"""
    )
    con.close()

    with pytest.raises(PermissionError, match="UNKNOWN_SETTLEMENT_RULE"):
        log_onebet_odd(
            match="LAL @ BOS",
            market="unregistered_market",
            selection="Over 220.5",
            odds=1.90,
            line=220.5,
            fair=0.55,
            db_path=db_file,
        )

    res = log_onebet_odd(
        match="LAL @ BOS",
        market="total_regular_time",
        selection="Over 219.5",
        odds=1.90,
        line=219.5,
        fair=0.5919,
        db_path=db_file,
    )
    assert res["settlement_rule"] == REG_ONLY

    con = duckdb.connect(str(db_file), read_only=True)
    rows = con.execute("SELECT market, settlement_rule FROM onebet_odds").fetchall()
    con.close()
    assert rows == [("total_regular_time", REG_ONLY)]
