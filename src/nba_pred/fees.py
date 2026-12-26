"""Verified venue fee schedules.

Kalshi: ``0.07 * C * p * (1 - p)``, rounded UP to the next cent per order for takers;
most standard markets have maker=0 (some series/combos charge maker -> set ``series_multiplier``).
Polymarket sports_fees_v3: ``0.05`` taker-only, exponent 1, 15% maker rebate.

``expected_fee`` = no rounding (for EV / sizing / RL reward).
``settled_fee`` = rounded up to the next cent per order (for ledger settlement).
"""
from __future__ import annotations

import math

KALSHI_TAKER, KALSHI_MAKER = 0.07, 0.0
POLY_TAKER, POLY_MAKER, POLY_REBATE = 0.05, 0.0, 0.15


def _coeff(venue: str | None, side: str = "taker", series_multiplier: float = 1.0) -> float:
    v = (venue or "kalshi").strip().lower()
    taker, maker = (POLY_TAKER, POLY_MAKER) if v in ("polymarket", "poly") else (KALSHI_TAKER, KALSHI_MAKER)
    return (taker if side == "taker" else maker) * float(series_multiplier)


def expected_fee(
    venue: str | None,
    contracts: float,
    price: float,
    side: str = "taker",
    series_multiplier: float = 1.0,
) -> float:
    p = float(price)
    return _coeff(venue, side, series_multiplier) * float(contracts) * p * (1.0 - p)


def settled_fee(
    venue: str | None,
    contracts: float,
    price: float,
    side: str = "taker",
    series_multiplier: float = 1.0,
) -> float:
    return math.ceil(expected_fee(venue, contracts, price, side, series_multiplier) * 100.0) / 100.0


def fee_per_contract(
    venue: str | None,
    price: float,
    side: str = "taker",
    series_multiplier: float = 1.0,
) -> float:
    p = float(price)
    return _coeff(venue, side, series_multiplier) * p * (1.0 - p)


def breakeven_fair_prob(
    venue: str | None,
    price: float,
    side: str = "taker",
    series_multiplier: float = 1.0,
) -> float:
    return float(price) + fee_per_contract(venue, price, side, series_multiplier)


def effective_fee_rate(
    venue: str | None,
    price: float,
    contracts: float,
    side: str = "taker",
    series_multiplier: float = 1.0,
) -> float:
    notional = float(contracts) * float(price)
    return settled_fee(venue, contracts, price, side, series_multiplier) / notional if notional > 0 else 0.0
