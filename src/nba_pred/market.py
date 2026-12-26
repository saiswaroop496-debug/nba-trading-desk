"""M0 Market anchor, power devigging, exchange microprice, and effective EV calculations."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def clip_prob(p: float | np.ndarray, eps: float = 1e-6) -> float | np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def logit(p: float | np.ndarray) -> float | np.ndarray:
    p_c = clip_prob(p)
    return np.log(p_c / (1.0 - p_c))


def inv_logit(x: float | np.ndarray) -> float | np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def american_to_decimal(american: float) -> float:
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_implied_prob(decimal_odds: float) -> float:
    return 1.0 / max(float(decimal_odds), 1.0001)


def devig_power(p1_raw: float, p2_raw: float) -> tuple[float, float]:
    """Power devigging: solve p1^k + p2^k = 1, removing favorite-longshot bias better than naive norm."""
    p1 = float(np.clip(p1_raw, 1e-5, 0.9999))
    p2 = float(np.clip(p2_raw, 1e-5, 0.9999))
    s = p1 + p2
    if abs(s - 1.0) < 1e-9:
        return p1, p2
    if s < 1.0:
        return p1 / s, p2 / s
    try:
        k = brentq(lambda x: (p1 ** x) + (p2 ** x) - 1.0, 1.0, 20.0)
        return float(p1 ** k), float(p2 ** k)
    except Exception:
        return p1 / s, p2 / s


def exchange_ev_effective(
    fair_prob: float,
    price_prob: float,
    commission_rate: float = 0.015,
    fill_prob: float = 1.0,
    adverse_selection: float = 0.0,
) -> float:
    """Effective EV for a binary contract paying 1.0 on win at probability price `price_prob`.
    Commission is charged on net winning profit (exchange standard).
    """
    p = float(clip_prob(fair_prob))
    q = float(clip_prob(price_prob))
    net_win = (1.0 - q) * (1.0 - commission_rate)
    raw_ev = p * net_win - (1.0 - p) * q
    return (raw_ev - adverse_selection) * float(np.clip(fill_prob, 0.0, 1.0))


def maker_quote_prices(
    fair_prob: float,
    half_spread: float = 0.015,
    commission_rate: float = 0.015,
    adverse_buffer: float = 0.005,
) -> tuple[float, float]:
    """Passive exchange maker bid/ask quotes adjusted for fees and adverse selection."""
    p = float(clip_prob(fair_prob, 0.01))
    margin = half_spread + adverse_buffer + commission_rate * p * (1.0 - p)
    bid = float(np.clip(p - margin, 0.01, 0.98))
    ask = float(np.clip(p + margin, 0.02, 0.99))
    return round(bid, 3), round(ask, 3)
