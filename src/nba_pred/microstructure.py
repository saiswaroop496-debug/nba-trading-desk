"""B2 Honest quote-based market microstructure toxicity and dynamic spread adjustment.

Designed for 60-120s / dead-ball forward-logged orderbook snapshots where tick-level
trade prints are unavailable. VPIN is strictly gated behind ``has_trade_prints=True``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Sequence

import numpy as np

# Default calibration scales for 60-120s forward-logged NBA exchange snapshots
_DEFAULT_WEIGHTS: dict[str, float] = {
    "mid_move_velocity": 0.35,
    "spread_widen_rate": 0.25,
    "depth_pull": 0.20,
    "cross_venue_lead_lag": 0.20,
}

# Normalization scales (empirical 95th-percentile moves on 60-120s NBA snapshots)
_SCALE_MID_VELOCITY_PER_MIN = 0.05
_SCALE_SPREAD_WIDEN_PER_MIN = 0.03
_SCALE_CROSS_VENUE_DIFF = 0.04


def _parse_ts_seconds(val: object) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        return val.timestamp()
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _extract_mid(snap: dict) -> float | None:
    if snap.get("mid_prob") is not None:
        return float(snap["mid_prob"])
    bid = snap.get("best_bid_prob")
    ask = snap.get("best_ask_prob")
    if bid is not None and ask is not None:
        return 0.5 * (float(bid) + float(ask))
    return None


def _extract_spread(snap: dict) -> float | None:
    if snap.get("spread") is not None:
        return max(0.0, float(snap["spread"]))
    bid = snap.get("best_bid_prob")
    ask = snap.get("best_ask_prob")
    if bid is not None and ask is not None:
        return max(0.0, float(ask) - float(bid))
    return None


def _extract_depth(snap: dict) -> float | None:
    bid_sz = snap.get("bid_size")
    ask_sz = snap.get("ask_size")
    if bid_sz is None and ask_sz is None:
        if snap.get("depth") is not None:
            return max(0.0, float(snap["depth"]))
        return None
    return max(0.0, float(bid_sz or 0.0)) + max(0.0, float(ask_sz or 0.0))


def compute_quote_toxicity(
    snapshots: Sequence[dict] | None = None,
    *,
    mid_move_velocity: float | None = None,
    spread_widen_rate: float | None = None,
    depth_pull: float | None = None,
    cross_venue_lead_lag: float | None = None,
    weights: dict[str, float] | None = None,
) -> dict:
    """Compute honest quote-based toxicity in [0.0, 1.0] from forward-logged snapshots.

    Features:
      - ``mid_move_velocity``: |d(mid)/dt| normalized across valid non-gap transitions.
      - ``spread_widen_rate``: positive d(spread)/dt normalized across valid transitions.
      - ``depth_pull``: fractional top-of-book depth contraction on consecutive snapshots.
      - ``cross_venue_lead_lag``: |mid_primary - mid_ref| divergence when a reference venue
        quote (``ref_mid_prob`` or ``cross_venue_mid``) is present.

    Explicitly skips transitions across gap markers (``is_gap=True`` or ``gap_marker=True``)
    so missed snapshots never produce fabricated velocity spikes.
    """
    snaps = list(snapshots) if snapshots else []
    n_snaps = len(snaps)
    n_valid_transitions = 0

    vel_vals: list[float] = []
    widen_vals: list[float] = []
    pull_vals: list[float] = []
    lead_lag_vals: list[float] = []

    for i, cur in enumerate(snaps):
        ref_mid = cur.get("ref_mid_prob")
        if ref_mid is None:
            ref_mid = cur.get("cross_venue_mid")
        cur_mid = _extract_mid(cur)
        if cur_mid is not None and ref_mid is not None:
            lead_lag_vals.append(abs(cur_mid - float(ref_mid)) / _SCALE_CROSS_VENUE_DIFF)

        if i == 0:
            continue
        prev = snaps[i - 1]
        if cur.get("is_gap") or cur.get("gap_marker") or prev.get("is_gap") or prev.get("gap_marker"):
            continue

        t_prev = _parse_ts_seconds(prev.get("observed_at") or prev.get("known_at") or prev.get("timestamp"))
        t_cur = _parse_ts_seconds(cur.get("observed_at") or cur.get("known_at") or cur.get("timestamp"))
        if t_prev is not None and t_cur is not None:
            dt_sec = t_cur - t_prev
            if dt_sec <= 0.0:
                continue
            dt_min = max(dt_sec / 60.0, 0.25)
        else:
            # Default 1-minute cadence when timestamps are omitted in unit inputs
            dt_min = 1.0

        n_valid_transitions += 1

        prev_mid = _extract_mid(prev)
        if cur_mid is not None and prev_mid is not None:
            vel_vals.append((abs(cur_mid - prev_mid) / dt_min) / _SCALE_MID_VELOCITY_PER_MIN)

        prev_spread = _extract_spread(prev)
        cur_spread = _extract_spread(cur)
        if prev_spread is not None and cur_spread is not None:
            widen = max(0.0, cur_spread - prev_spread) / dt_min
            widen_vals.append(widen / _SCALE_SPREAD_WIDEN_PER_MIN)

        prev_depth = _extract_depth(prev)
        cur_depth = _extract_depth(cur)
        if prev_depth is not None and cur_depth is not None and prev_depth > 0.0:
            pull = max(0.0, prev_depth - cur_depth) / prev_depth
            pull_vals.append(pull)

    comp_vel = float(np.clip(mid_move_velocity if mid_move_velocity is not None else (np.mean(vel_vals) if vel_vals else 0.0), 0.0, 1.0))
    comp_widen = float(np.clip(spread_widen_rate if spread_widen_rate is not None else (np.mean(widen_vals) if widen_vals else 0.0), 0.0, 1.0))
    comp_pull = float(np.clip(depth_pull if depth_pull is not None else (np.mean(pull_vals) if pull_vals else 0.0), 0.0, 1.0))
    comp_lead = float(np.clip(cross_venue_lead_lag if cross_venue_lead_lag is not None else (np.mean(lead_lag_vals) if lead_lag_vals else 0.0), 0.0, 1.0))

    w = dict(_DEFAULT_WEIGHTS)
    if weights:
        w.update({k: max(0.0, float(v)) for k, v in weights.items() if k in w})
    w_sum = sum(w.values()) or 1.0

    score = (
        w["mid_move_velocity"] * comp_vel
        + w["spread_widen_rate"] * comp_widen
        + w["depth_pull"] * comp_pull
        + w["cross_venue_lead_lag"] * comp_lead
    ) / w_sum
    score = float(np.clip(score, 0.0, 1.0))

    if score >= 0.65:
        regime = "high"
    elif score >= 0.30:
        regime = "moderate"
    else:
        regime = "low"

    return {
        "toxicity_score": round(score, 6),
        "mid_move_velocity": round(comp_vel, 6),
        "spread_widen_rate": round(comp_widen, 6),
        "depth_pull": round(comp_pull, 6),
        "cross_venue_lead_lag": round(comp_lead, 6),
        "n_snapshots": n_snaps,
        "n_valid_transitions": n_valid_transitions,
        "calibrated_on": "forward_logged_snapshots",
        "regime": regime,
    }


def dynamic_quote_adjustment(
    base_half_spread: float,
    toxicity_score: float,
    steam_score: float = 0.0,
    *,
    max_half_spread: float = 0.12,
    toxicity_multiplier: float = 1.5,
    steam_multiplier: float = 0.8,
) -> dict:
    """Widen passive maker half-spread and adverse buffer smoothly with toxicity and steam."""
    base = max(0.0, float(base_half_spread))
    tox = float(np.clip(toxicity_score, 0.0, 1.0))
    steam = float(np.clip(steam_score, 0.0, 1.0))

    spread_multiplier = 1.0 + toxicity_multiplier * tox + steam_multiplier * steam
    adjusted_half_spread = float(np.clip(base * spread_multiplier, base, max_half_spread))
    adverse_buffer = float(np.clip(0.005 + 0.035 * tox + 0.025 * steam, 0.0, 0.10))
    quote_safe = bool(tox < 0.65 and steam < 0.70)

    return {
        "base_half_spread": round(base, 6),
        "adjusted_half_spread": round(adjusted_half_spread, 6),
        "adverse_buffer": round(adverse_buffer, 6),
        "spread_multiplier": round(spread_multiplier, 6),
        "toxicity_score": round(tox, 6),
        "steam_score": round(steam, 6),
        "quote_safe": quote_safe,
    }


def compute_vpin_toxicity(
    trade_prints: Sequence[dict] | None = None,
    *,
    has_trade_prints: bool = False,
    bucket_volume: float = 100.0,
    n_buckets: int = 20,
) -> dict:
    """Volume-Synchronized Probability of Informed Trading (VPIN).

    Strictly gated behind ``has_trade_prints=True``; when trade prints are not
    available, returns ``{"enabled": False, "vpin": None, "reason": "NO_TRADE_PRINTS"}``
    rather than fabricating VPIN from quote snapshots.
    """
    if not has_trade_prints:
        return {"enabled": False, "vpin": None, "reason": "NO_TRADE_PRINTS"}

    prints = list(trade_prints) if trade_prints else []
    if not prints or bucket_volume <= 0.0:
        return {"enabled": False, "vpin": None, "reason": "INSUFFICIENT_TRADE_PRINTS"}

    buckets: list[tuple[float, float]] = []
    cur_buy = 0.0
    cur_sell = 0.0
    cur_vol = 0.0
    b_vol = float(bucket_volume)

    for tr in prints:
        vol = max(0.0, float(tr.get("volume", tr.get("size", 0.0)) or 0.0))
        if vol <= 0.0:
            continue
        side = str(tr.get("side", "")).strip().lower()
        if side in ("buy", "b", "yes", "bid", "taker_buy"):
            buy_frac = 1.0
        elif side in ("sell", "s", "no", "ask", "taker_sell"):
            buy_frac = 0.0
        elif tr.get("buy_volume") is not None and tr.get("sell_volume") is not None:
            bv = max(0.0, float(tr["buy_volume"]))
            sv = max(0.0, float(tr["sell_volume"]))
            tot = bv + sv
            if tot <= 0.0:
                continue
            buy_frac = bv / tot
            vol = tot
        else:
            buy_frac = 0.5

        rem = vol
        while rem > 0.0:
            space = b_vol - cur_vol
            take = min(rem, space)
            cur_buy += take * buy_frac
            cur_sell += take * (1.0 - buy_frac)
            cur_vol += take
            rem -= take
            if cur_vol >= b_vol - 1e-9:
                buckets.append((cur_buy, cur_sell))
                cur_buy = 0.0
                cur_sell = 0.0
                cur_vol = 0.0

    if not buckets:
        return {"enabled": False, "vpin": None, "reason": "INSUFFICIENT_TRADE_PRINTS"}

    recent = buckets[-max(1, int(n_buckets)) :]
    imbalances = [abs(b - s) / max(b + s, 1e-9) for b, s in recent]
    vpin = float(np.clip(np.mean(imbalances), 0.0, 1.0))

    return {
        "enabled": True,
        "vpin": round(vpin, 6),
        "n_buckets": len(recent),
        "reason": "OK",
    }
