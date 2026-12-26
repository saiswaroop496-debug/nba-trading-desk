"""Shadow-only coarse discrete-state Value Iteration MDP & rule baseline for bet timing.

Enforces:
- ``SHADOW_ONLY = True`` (advisory only; never auto-executes).
- Action granularity strictly matches 60-120s / dead-ball logging cadence:
  ``("abstain", "bet_now", "wait_next_snapshot", "wait_until_dead_ball")``.
- Reward is realized CLV vs last executable pre-tip mid close minus Kalshi-style
  nonlinear fees (``coeff * p * (1 - p)``), never model fair price.
- Pessimistic limit-cross fills with toxicity-conditional ``P(fill)``.
- Requires real logged trajectories (``min_paths >= 200``); synthetic paths forbidden.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

SHADOW_ONLY: bool = True
ACTIONS: tuple[str, ...] = (
    "abstain",
    "bet_now",
    "wait_next_snapshot",
    "wait_until_dead_ball",
)
MIN_REAL_PATHS: int = 200


def kalshi_nonlinear_fee(price_prob: float, coeff: float = 0.07) -> float:
    """Kalshi-style nonlinear fee: ``coeff * p * (1 - p)``."""
    p = float(np.clip(price_prob, 1e-6, 1.0 - 1e-6))
    return float(max(0.0, float(coeff)) * p * (1.0 - p))


def pessimistic_fill_prob(
    toxicity_score: float,
    *,
    is_dead_ball: bool = False,
    spread: float = 0.02,
    base_fill: float = 0.85,
) -> float:
    """Pessimistic limit-cross fill probability conditioned on quote toxicity & dead-ball state."""
    tox = float(np.clip(toxicity_score, 0.0, 1.0))
    spr = max(0.0, float(spread))
    dead_bonus = 0.08 if is_dead_ball else -0.10
    p_fill = float(base_fill) * (1.0 - 0.60 * tox) + dead_bonus - 1.5 * spr
    return float(np.clip(p_fill, 0.05, 0.95))


def realized_clv_reward(
    exec_price_prob: float,
    close_mid_prob: float,
    *,
    fee_coeff: float = 0.07,
    side: str = "buy",
    filled: bool = True,
) -> float:
    """Realized CLV vs last executable pre-tip mid close minus Kalshi nonlinear fee."""
    if not filled:
        return 0.0
    exec_p = float(np.clip(exec_price_prob, 1e-6, 1.0 - 1e-6))
    close_p = float(np.clip(close_mid_prob, 1e-6, 1.0 - 1e-6))
    clv = (close_p - exec_p) if str(side).lower() != "sell" else (exec_p - close_p)
    fee = kalshi_nonlinear_fee(exec_p, coeff=fee_coeff)
    return float(clv - fee)


def rule_timing_decision(
    *,
    edge: float,
    tau: float = 0.02,
    is_dead_ball: bool = False,
    toxicity_score: float = 0.0,
    max_toxicity: float = 0.35,
    snapshots_remaining: int = 1,
) -> dict:
    """Rule-based timing baseline: bet now if edge > tau, dead-ball, and low toxicity."""
    e = float(edge)
    t = float(tau)
    tox = float(np.clip(toxicity_score, 0.0, 1.0))
    rem = int(snapshots_remaining)

    if e <= t:
        action = "abstain"
        reason = f"EDGE_BELOW_TAU: edge {e:.4f} <= tau {t:.4f}"
    elif is_dead_ball and tox <= max_toxicity:
        action = "bet_now"
        reason = f"DEAD_BALL_LOW_TOX: edge {e:.4f} > tau {t:.4f}, tox {tox:.2f} <= {max_toxicity:.2f}"
    elif rem <= 0:
        action = "abstain"
        reason = "TERMINAL_NO_DEAD_BALL_OR_HIGH_TOX"
    elif not is_dead_ball and tox <= max_toxicity:
        action = "wait_until_dead_ball"
        reason = f"ACTIVE_CLOCK_WAIT_DEAD_BALL: edge {e:.4f} > tau {t:.4f}"
    else:
        action = "wait_next_snapshot"
        reason = f"HIGH_TOXICITY_WAIT: tox {tox:.2f} > {max_toxicity:.2f}"

    return {
        "action": action,
        "reason": reason,
        "shadow_only": SHADOW_ONLY,
        "edge": e,
        "tau": t,
        "is_dead_ball": bool(is_dead_ball),
        "toxicity_score": tox,
    }


def discretize_state(
    *,
    edge: float,
    toxicity_score: float,
    is_dead_ball: bool,
    snapshots_remaining: int,
    tau: float = 0.02,
) -> tuple[str, str, str, str]:
    """Map continuous observation to a coarse discrete MDP state."""
    e = float(edge)
    if e <= 0.0:
        e_b = "neg"
    elif e <= tau:
        e_b = "sub_tau"
    elif e <= 2.0 * tau:
        e_b = "mod_edge"
    else:
        e_b = "high_edge"

    tox = float(np.clip(toxicity_score, 0.0, 1.0))
    if tox < 0.30:
        tox_b = "low_tox"
    elif tox < 0.65:
        tox_b = "mod_tox"
    else:
        tox_b = "high_tox"

    cad_b = "dead_ball" if is_dead_ball else "active_clock"

    rem = int(snapshots_remaining)
    if rem <= 0:
        time_b = "terminal"
    elif rem == 1:
        time_b = "late"
    elif rem <= 4:
        time_b = "mid"
    else:
        time_b = "early"

    return (e_b, tox_b, cad_b, time_b)


def fit_value_iteration(
    trajectories: Sequence[Sequence[dict]],
    *,
    min_paths: int = MIN_REAL_PATHS,
    gamma: float = 0.98,
    fee_coeff: float = 0.07,
    tau: float = 0.02,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> dict:
    """Fit coarse discrete-state Value Iteration MDP on real logged trajectories.

    Refuses synthetic paths (``is_synthetic=True`` or ``source='synthetic'``) and
    requires ``min_paths >= 200`` real logged trajectories.
    """
    if int(min_paths) < MIN_REAL_PATHS:
        raise ValueError(f"min_paths must be >= {MIN_REAL_PATHS}, got {min_paths}")

    paths = list(trajectories) if trajectories else []
    for path in paths:
        for step in path:
            if step.get("is_synthetic") or str(step.get("source", "")).strip().lower() == "synthetic":
                raise ValueError("SYNTHETIC_PATHS_FORBIDDEN: real logged trajectories required")

    if len(paths) < int(min_paths):
        return {
            "trained": False,
            "shadow_only": SHADOW_ONLY,
            "n_paths": len(paths),
            "min_paths": int(min_paths),
            "actions": ACTIONS,
            "policy": {},
            "value_table": {},
            "reason": f"INSUFFICIENT_REAL_PATHS: {len(paths)} < {int(min_paths)}",
        }

    # Empirical transition counts & reward accumulators: (state, action) -> ...
    trans_counts: dict[tuple[tuple[str, str, str, str], str], dict[tuple[str, str, str, str] | None, int]] = {}
    reward_sums: dict[tuple[tuple[str, str, str, str], str], float] = {}
    visit_counts: dict[tuple[tuple[str, str, str, str], str], int] = {}
    states: set[tuple[str, str, str, str]] = set()

    for path in paths:
        n_steps = len(path)
        for idx, step in enumerate(path):
            s = discretize_state(
                edge=float(step.get("edge", 0.0)),
                toxicity_score=float(step.get("toxicity_score", 0.0)),
                is_dead_ball=bool(step.get("is_dead_ball", False)),
                snapshots_remaining=int(step.get("snapshots_remaining", max(0, n_steps - 1 - idx))),
                tau=tau,
            )
            states.add(s)

            # Evaluate terminal/continuation actions observed or counterfactual from logged step
            exec_p = float(step.get("exec_price_prob", step.get("mid_prob", 0.5)))
            close_p = float(step.get("close_mid_prob", exec_p))
            p_fill = pessimistic_fill_prob(
                float(step.get("toxicity_score", 0.0)),
                is_dead_ball=bool(step.get("is_dead_ball", False)),
                spread=float(step.get("spread", 0.02)),
            )
            r_bet = p_fill * realized_clv_reward(
                exec_p,
                close_p,
                fee_coeff=fee_coeff,
                side=str(step.get("side", "buy")),
                filled=True,
            )

            next_s: tuple[str, str, str, str] | None = None
            if idx + 1 < n_steps:
                nxt = path[idx + 1]
                next_s = discretize_state(
                    edge=float(nxt.get("edge", 0.0)),
                    toxicity_score=float(nxt.get("toxicity_score", 0.0)),
                    is_dead_ball=bool(nxt.get("is_dead_ball", False)),
                    snapshots_remaining=int(nxt.get("snapshots_remaining", max(0, n_steps - 2 - idx))),
                    tau=tau,
                )
                states.add(next_s)

            # Abstain -> terminal 0 reward
            key_abs = (s, "abstain")
            visit_counts[key_abs] = visit_counts.get(key_abs, 0) + 1
            reward_sums[key_abs] = reward_sums.get(key_abs, 0.0) + 0.0
            trans_counts.setdefault(key_abs, {})[None] = trans_counts.get(key_abs, {}).get(None, 0) + 1

            # Bet now -> terminal pessimistic CLV reward
            key_bet = (s, "bet_now")
            visit_counts[key_bet] = visit_counts.get(key_bet, 0) + 1
            reward_sums[key_bet] = reward_sums.get(key_bet, 0.0) + r_bet
            trans_counts.setdefault(key_bet, {})[None] = trans_counts.get(key_bet, {}).get(None, 0) + 1

            # Wait next snapshot -> transition to next_s if available
            key_wait = (s, "wait_next_snapshot")
            visit_counts[key_wait] = visit_counts.get(key_wait, 0) + 1
            reward_sums[key_wait] = reward_sums.get(key_wait, 0.0)
            trans_counts.setdefault(key_wait, {})[next_s] = trans_counts.get(key_wait, {}).get(next_s, 0) + 1

            # Wait until dead ball -> transition to next dead-ball step in path if any
            dead_next: tuple[str, str, str, str] | None = None
            for j in range(idx + 1, n_steps):
                if path[j].get("is_dead_ball"):
                    dj = path[j]
                    dead_next = discretize_state(
                        edge=float(dj.get("edge", 0.0)),
                        toxicity_score=float(dj.get("toxicity_score", 0.0)),
                        is_dead_ball=True,
                        snapshots_remaining=int(dj.get("snapshots_remaining", max(0, n_steps - 1 - j))),
                        tau=tau,
                    )
                    states.add(dead_next)
                    break
            key_db = (s, "wait_until_dead_ball")
            visit_counts[key_db] = visit_counts.get(key_db, 0) + 1
            reward_sums[key_db] = reward_sums.get(key_db, 0.0)
            trans_counts.setdefault(key_db, {})[dead_next] = trans_counts.get(key_db, {}).get(dead_next, 0) + 1

    V: dict[tuple[str, str, str, str], float] = {s: 0.0 for s in states}
    policy: dict[tuple[str, str, str, str], str] = {s: "abstain" for s in states}

    iters = 0
    for it in range(1, int(max_iter) + 1):
        iters = it
        delta = 0.0
        new_V = dict(V)
        for s in states:
            best_q = float("-inf")
            best_a = "abstain"
            for a in ACTIONS:
                k = (s, a)
                n_vis = visit_counts.get(k, 0)
                if n_vis == 0:
                    q_val = 0.0 if a == "abstain" else float("-inf")
                else:
                    avg_r = reward_sums[k] / n_vis
                    cont = 0.0
                    for ns, cnt in trans_counts[k].items():
                        if ns is not None:
                            cont += (cnt / n_vis) * V.get(ns, 0.0)
                    q_val = avg_r + float(gamma) * cont
                if q_val > best_q:
                    best_q = q_val
                    best_a = a
            new_V[s] = best_q if best_q > float("-inf") else 0.0
            policy[s] = best_a
            delta = max(delta, abs(new_V[s] - V[s]))
        V = new_V
        if delta < tol:
            break

    return {
        "trained": True,
        "shadow_only": SHADOW_ONLY,
        "n_paths": len(paths),
        "min_paths": int(min_paths),
        "actions": ACTIONS,
        "iterations": iters,
        "policy": {"|".join(k): v for k, v in policy.items()},
        "value_table": {"|".join(k): round(float(v), 6) for k, v in V.items()},
        "reason": "OK",
    }


def recommend_timing_action(
    *,
    edge: float,
    toxicity_score: float = 0.0,
    is_dead_ball: bool = False,
    snapshots_remaining: int = 1,
    tau: float = 0.02,
    policy_bundle: dict | None = None,
) -> dict:
    """Shadow advisor combining the rule baseline with the trained Value Iteration MDP."""
    baseline = rule_timing_decision(
        edge=edge,
        tau=tau,
        is_dead_ball=is_dead_ball,
        toxicity_score=toxicity_score,
        snapshots_remaining=snapshots_remaining,
    )
    state = discretize_state(
        edge=edge,
        toxicity_score=toxicity_score,
        is_dead_ball=is_dead_ball,
        snapshots_remaining=snapshots_remaining,
        tau=tau,
    )
    state_key = "|".join(state)
    if policy_bundle and policy_bundle.get("trained"):
        mdp_action = policy_bundle.get("policy", {}).get(state_key, baseline["action"])
        mdp_value = policy_bundle.get("value_table", {}).get(state_key, 0.0)
        return {
            "action": mdp_action,
            "baseline_action": baseline["action"],
            "state_key": state_key,
            "expected_clv_value": mdp_value,
            "source": "shadow_value_iteration",
            "shadow_only": SHADOW_ONLY,
        }
    return {
        "action": baseline["action"],
        "baseline_action": baseline["action"],
        "state_key": state_key,
        "expected_clv_value": None,
        "source": "rule_baseline_fallback",
        "shadow_only": SHADOW_ONLY,
    }
