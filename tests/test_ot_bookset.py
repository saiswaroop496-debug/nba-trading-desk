"""Tests for OT-aware bookset, rescue, and 1xBet 'X' insurance sizing."""
from __future__ import annotations

import pytest

from nba_pred.ot_bookset import compute_ot_bookset_plan


def test_bookset_lock_guarantees_profit():
    # Pre-game Under 1000 @ 1.90; in Q4 live Over rises to 2.40 -> lock in guaranteed profit!
    plan = compute_ot_bookset_plan(
        position_type="under",
        stake=1000.0,
        entry_odds=1.90,
        p_ot=0.22,
        hedge_odds=2.40,
        clock_sec=90.0,
        abs_margin=2.0,
    )
    assert plan.action == "BOOKSET_LOCK"
    assert plan.urgency == "HIGH"
    assert plan.hedge_stake == pytest.approx(791.67, abs=0.05)
    assert plan.guaranteed_pnl == pytest.approx(108.33, abs=0.05)


def test_bookset_lock_with_margin():
    plan = compute_ot_bookset_plan(
        position_type="under",
        stake=1000.0,
        entry_odds=2.10,
        p_ot=0.25,
        hedge_odds=2.05,
        clock_sec=60.0,
        abs_margin=0.0,
    )
    assert plan.action == "BOOKSET_LOCK"
    assert plan.guaranteed_pnl == pytest.approx(75.61, abs=0.05)


def test_bookset_hold_when_low_ot_and_no_arb():
    plan = compute_ot_bookset_plan(
        position_type="under",
        stake=1000.0,
        entry_odds=1.90,
        p_ot=0.04,
        hedge_odds=1.85,
        x_odds=22.0,
    )
    assert plan.action == "HOLD"
    assert plan.urgency == "LOW"


def test_insure_with_x_regular_time_draw():
    plan = compute_ot_bookset_plan(
        position_type="under",
        stake=1000.0,
        entry_odds=1.90,
        p_ot=0.20,
        x_odds=5.50,
        clock_sec=120.0,
        abs_margin=2.0,
    )
    assert plan.action == "INSURE_X"
    assert plan.breakeven_x_odds == pytest.approx(5.0, abs=0.05)
    assert plan.x_ev_pct == pytest.approx(10.0, abs=0.1)
    assert plan.hedge_stake == pytest.approx(222.22, abs=0.05)
    assert plan.ot_protected_pnl == pytest.approx(677.78, abs=0.05)
