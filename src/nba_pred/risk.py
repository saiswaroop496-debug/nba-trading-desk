"""Exchange fractional Kelly risk sizer, correlation guards, and drawdown kill-switch."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from nba_pred.market import clip_prob, exchange_ev_effective


@dataclass
class BetSizingDecision:
    stake_fraction: float
    ev_effective: float
    full_kelly: float
    approved: bool
    reason: str


def fractional_kelly_exchange(
    fair_prob: float,
    price_prob: float,
    *,
    commission_rate: float = 0.015,
    fill_prob: float = 1.0,
    adverse_selection: float = 0.0,
    kelly_fraction: float = 0.25,
    max_single_bet: float = 0.015,
    min_ev: float = 0.01,
    disagreement: float = 0.0,
    disagreement_cap: float = 0.65,
    same_game_used: float = 0.0,
    same_game_cap: float = 0.025,
    current_drawdown: float = 0.0,
    max_drawdown_stop: float = 0.12,
    market_depth_usd: float | None = None,
    bankroll_usd: float = 10_000.0,
    max_depth_participation: float = 0.25,
    fee_per_contract: float | None = None,
) -> BetSizingDecision:
    vals_ok = all(
        math.isfinite(float(v))
        for v in (
            fair_prob, price_prob, commission_rate, fill_prob, adverse_selection,
            kelly_fraction, max_single_bet, min_ev, disagreement, same_game_used,
            current_drawdown, bankroll_usd,
        )
    ) and (market_depth_usd is None or math.isfinite(float(market_depth_usd))) and (
        fee_per_contract is None or math.isfinite(float(fee_per_contract))
    )
    if not vals_ok:
        return BetSizingDecision(0.0, 0.0, 0.0, False, "INVALID_NONFINITE_INPUT")
    if float(price_prob) <= 0.0 or float(price_prob) >= 1.0 or float(fair_prob) <= 0.0 or float(fair_prob) >= 1.0:
        return BetSizingDecision(0.0, 0.0, 0.0, False, "INVALID_PROBABILITY")
    if current_drawdown >= max_drawdown_stop:
        return BetSizingDecision(0.0, 0.0, 0.0, False, f"KILL_SWITCH: drawdown {current_drawdown:.1%} >= {max_drawdown_stop:.1%}")
    if disagreement > disagreement_cap:
        return BetSizingDecision(0.0, 0.0, 0.0, False, f"ABSTAIN: ensemble disagreement {disagreement:.3f} > {disagreement_cap:.3f}")

    ev_eff = exchange_ev_effective(
        fair_prob,
        price_prob,
        commission_rate=commission_rate,
        fill_prob=fill_prob,
        adverse_selection=adverse_selection,
        fee_per_contract=fee_per_contract,
    )
    if ev_eff < min_ev:
        return BetSizingDecision(0.0, ev_eff, 0.0, False, f"NO_EDGE: ev_eff {ev_eff:.4f} < {min_ev:.4f}")

    p = float(clip_prob(fair_prob))
    q = float(clip_prob(price_prob))
    if fee_per_contract is not None:
        fpc = float(max(0.0, fee_per_contract))
        net_win = 1.0 - q
        if net_win <= 0:
            return BetSizingDecision(0.0, ev_eff, 0.0, False, "INVALID_ODDS")
        ev_given_fill = (p - q - fpc) - adverse_selection
        full_k = max(0.0, ev_given_fill / max(net_win * max(1.0 - fpc / max(net_win, 1e-6), 1e-6), 1e-6)) if fpc > 0 else max(0.0, ev_given_fill / net_win)
    else:
        net_win = (1.0 - q) * (1.0 - commission_rate)
        if net_win <= 0:
            return BetSizingDecision(0.0, ev_eff, 0.0, False, "INVALID_ODDS")
        ev_given_fill = (p * net_win - (1.0 - p) * q) - adverse_selection
        full_k = max(0.0, ev_given_fill / net_win)
    scaled = full_k * kelly_fraction * float(np.clip(fill_prob, 0.0, 1.0))
    remaining_game_room = max(0.0, same_game_cap - same_game_used)
    depth_cap_fraction = float("inf")
    if market_depth_usd is not None:
        if market_depth_usd <= 0.0 or bankroll_usd <= 0.0 or max_depth_participation <= 0.0:
            return BetSizingDecision(0.0, ev_eff, full_k, False, "DEPTH_CAP_ZERO: no visible market depth")
        depth_cap_fraction = (float(market_depth_usd) * float(max_depth_participation)) / float(bankroll_usd)

    pre_depth_cap = float(min(scaled, max_single_bet, remaining_game_room))
    capped = float(min(pre_depth_cap, depth_cap_fraction))
    if capped <= 1e-4:
        reason = "DEPTH_CAP_REACHED" if depth_cap_fraction < pre_depth_cap else "SAME_GAME_CAP_REACHED"
        return BetSizingDecision(0.0, ev_eff, full_k, False, reason)
    if market_depth_usd is not None and depth_cap_fraction < pre_depth_cap:
        return BetSizingDecision(capped, ev_eff, full_k, True, "APPROVED_DEPTH_CAPPED")
    return BetSizingDecision(capped, ev_eff, full_k, True, "APPROVED")


_OVER_RE = re.compile(r"\b(over|o|yes)\b", flags=re.IGNORECASE)
_UNDER_RE = re.compile(r"\b(under|u|no)\b", flags=re.IGNORECASE)


def _infer_is_over(selection: str) -> bool | None:
    sel = str(selection or "").strip().lower()
    if _OVER_RE.search(sel):
        return True
    if _UNDER_RE.search(sel):
        return False
    return None


def _default_ot_beta(market: str, is_over: bool | None) -> float:
    mkt = str(market or "").strip().lower()
    if any(tok in mkt for tok in ("team_total", "total")):
        if is_over is True:
            return 1.35
        if is_over is False:
            return -1.35
        return 0.50
    if any(tok in mkt for tok in ("prop", "pts", "reb", "ast", "pra", "min", "fg3m", "player")):
        if is_over is True:
            return 1.25
        if is_over is False:
            return -1.20
        return 0.40
    # Spread / moneyline carry lower directional OT skew
    return 0.35


def ot_scenario_joint_stress(tickets: list[dict], ot_cap: float = 0.035) -> dict:
    """Mark a same-game ticket basket to the 'game goes to OT' stress scenario.

    Each ticket dict contains ``stake_fraction``, ``market``, ``selection``, and
    optional ``ot_beta`` / ``is_over``. Correlated Overs accumulate positive OT
    beta while correlated Unders accumulate negative OT loss stress; opposing
    Over/Under legs partially offset down to a 15% basis-risk floor.
    """
    cap = float(ot_cap)
    if not tickets:
        return {
            "approved": True,
            "ot_scenario_exposure": 0.0,
            "ot_cap": cap,
            "scale_factor": 1.0,
            "reason": "OK_EMPTY",
        }
    if cap <= 0.0:
        return {
            "approved": False,
            "ot_scenario_exposure": 0.0,
            "ot_cap": cap,
            "scale_factor": 0.0,
            "reason": f"OT_CAP_ZERO: ot_cap {cap:.4f} <= 0",
        }

    signed_exposure = 0.0
    total_stake = 0.0
    for t in tickets:
        stake = max(0.0, float(t.get("stake_fraction", 0.0)))
        if stake <= 0.0:
            continue
        total_stake += stake
        market = t.get("market", "")
        selection = t.get("selection", "")
        if "is_over" in t and t["is_over"] is not None:
            is_over = bool(t["is_over"])
        else:
            is_over = _infer_is_over(selection)
        if "ot_beta" in t and t["ot_beta"] is not None:
            beta = float(t["ot_beta"])
        else:
            beta = _default_ot_beta(market, is_over)
        signed_exposure += stake * beta

    # Directional OT scenario stress with small residual basis risk for hedged legs
    basis_floor = 0.15 * total_stake
    ot_exposure = float(max(abs(signed_exposure), basis_floor))

    if ot_exposure <= cap:
        return {
            "approved": True,
            "ot_scenario_exposure": ot_exposure,
            "ot_cap": cap,
            "scale_factor": 1.0,
            "reason": f"APPROVED: ot_exposure {ot_exposure:.4f} <= {cap:.4f}",
        }

    scale = float(cap / ot_exposure)
    return {
        "approved": False,
        "ot_scenario_exposure": ot_exposure,
        "ot_cap": cap,
        "scale_factor": scale,
        "reason": f"OT_STRESS_CAP: ot_exposure {ot_exposure:.4f} > {cap:.4f} (scale {scale:.3f})",
    }


def slate_ot_stress_check(
    slate_tickets: list[dict],
    max_slate_ot_loss: float = 0.06,
    *,
    per_game_ot_cap: float = 0.035,
) -> dict:
    """Enforce a slate-level OT shock cap on top of per-game ``ot_scenario_joint_stress``.

    Groups tickets by ``game_id``, applies per-game ``ot_scenario_joint_stress(ot_cap=per_game_ot_cap)``,
    and sums post-per-game-cap OT exposures across the slate against ``max_slate_ot_loss``.
    """
    slate_cap = float(max_slate_ot_loss)
    game_cap = float(per_game_ot_cap)
    if not slate_tickets:
        return {
            "approved": True,
            "slate_ot_exposure": 0.0,
            "max_slate_ot_loss": slate_cap,
            "per_game_ot_cap": game_cap,
            "scale_factor": 1.0,
            "per_game": {},
            "reason": "OK_EMPTY",
        }
    if slate_cap <= 0.0:
        return {
            "approved": False,
            "slate_ot_exposure": 0.0,
            "max_slate_ot_loss": slate_cap,
            "per_game_ot_cap": game_cap,
            "scale_factor": 0.0,
            "per_game": {},
            "reason": f"SLATE_OT_CAP_ZERO: max_slate_ot_loss {slate_cap:.4f} <= 0",
        }

    by_game: dict[str, list[dict]] = {}
    for t in slate_tickets:
        gid = str(t.get("game_id") or "__default__")
        by_game.setdefault(gid, []).append(t)

    per_game: dict[str, dict] = {}
    slate_ot_exposure = 0.0
    all_games_ok = True
    for gid, g_tickets in by_game.items():
        res = ot_scenario_joint_stress(g_tickets, ot_cap=game_cap)
        per_game[gid] = res
        if not res["approved"]:
            all_games_ok = False
        effective_game_exp = float(res["ot_scenario_exposure"]) * float(res["scale_factor"])
        slate_ot_exposure += effective_game_exp

    if slate_ot_exposure > slate_cap:
        scale = float(slate_cap / slate_ot_exposure)
        return {
            "approved": False,
            "slate_ot_exposure": float(slate_ot_exposure),
            "max_slate_ot_loss": slate_cap,
            "per_game_ot_cap": game_cap,
            "scale_factor": scale,
            "per_game": per_game,
            "reason": f"SLATE_OT_STRESS_CAP: slate_ot_exposure {slate_ot_exposure:.4f} > {slate_cap:.4f} (scale {scale:.3f})",
        }

    if not all_games_ok:
        return {
            "approved": False,
            "slate_ot_exposure": float(slate_ot_exposure),
            "max_slate_ot_loss": slate_cap,
            "per_game_ot_cap": game_cap,
            "scale_factor": 1.0,
            "per_game": per_game,
            "reason": "PER_GAME_OT_STRESS_CAP_EXCEEDED",
        }

    return {
        "approved": True,
        "slate_ot_exposure": float(slate_ot_exposure),
        "max_slate_ot_loss": slate_cap,
        "per_game_ot_cap": game_cap,
        "scale_factor": 1.0,
        "per_game": per_game,
        "reason": f"APPROVED: slate_ot_exposure {slate_ot_exposure:.4f} <= {slate_cap:.4f}",
    }
