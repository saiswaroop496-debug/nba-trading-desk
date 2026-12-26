"""Unit tests for verified nonlinear Kalshi & Polymarket fee schedules."""
from __future__ import annotations

from nba_pred import fees


def test_kalshi_taker_formula():
    assert abs(fees.expected_fee("kalshi", 100, 0.50, "taker") - 1.75) < 1e-9


def test_kalshi_round_up():
    assert fees.settled_fee("kalshi", 100, 0.64, "taker") == 1.62  # 1.6128 -> 1.62


def test_maker_free_standard():
    assert fees.settled_fee("kalshi", 100, 0.50, "maker") == 0.0


def test_breakeven():
    assert abs(fees.breakeven_fair_prob("kalshi", 0.64, "taker") - (0.64 + 0.07 * 0.64 * 0.36)) < 1e-9


def test_flat_fee_wrong_shape():
    assert fees.effective_fee_rate("kalshi", 0.50, 100, "taker") > 0.03  # ~3.5%, not 1.5%


def test_polymarket_taker():
    assert abs(fees.expected_fee("polymarket", 100, 0.50, "taker") - 1.25) < 1e-9
