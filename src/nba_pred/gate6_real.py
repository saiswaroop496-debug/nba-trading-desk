"""Real Gate 6: functionally verify risk caps, PAPER_ONLY, and fail-closed live lock."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def evaluate_gate6() -> dict[str, Any]:
    """Run functional assertions against ``risk.py`` and ``paper.py`` guardrails."""
    details: dict[str, Any] = {}
    ok = True

    try:
        from nba_pred import paper, risk
    except Exception as exc:
        return {"passed": False, "reason": f"import:{exc}", "details": details}

    # 1. PAPER_ONLY must be True and check_live_execution_allowed must fail closed
    try:
        details["paper_only"] = bool(getattr(paper, "PAPER_ONLY", False))
        ok &= details["paper_only"]

        res = paper.check_live_execution_allowed(
            db_path=Path("__missing__.duckdb"),
            eval_path=Path("__missing__.json"),
            allow_live_override=True,
        )
        details["fail_closed"] = not bool(res.get("allowed", True))
        ok &= details["fail_closed"]
    except Exception as exc:
        details["paper_check_error"] = str(exc)
        ok = False

    # 2. Same-game OT scenario cap must reject/scale oversized correlated Over basket
    try:
        tickets = [
            {
                "game_id": "g1",
                "stake_fraction": 0.05,
                "market": "total",
                "selection": "over",
                "is_over": True,
            }
            for _ in range(4)
        ]
        r_sg = risk.ot_scenario_joint_stress(tickets, ot_cap=0.035)
        sg_capped = (r_sg.get("approved") is False) or (float(r_sg.get("scale_factor", 1.0)) < 1.0)
        details["same_game_ot_cap"] = bool(sg_capped)
        ok &= bool(sg_capped)
    except Exception as exc:
        details["same_game_error"] = str(exc)
        ok = False

    # 3. Slate OT stress cap must reject/scale oversized multi-game Over exposure
    try:
        slate = [
            {
                "game_id": f"g{i}",
                "stake_fraction": 0.05,
                "market": "total",
                "selection": "over",
                "is_over": True,
            }
            for i in range(4)
        ]
        r_sl = risk.slate_ot_stress_check(slate, max_slate_ot_loss=0.06)
        sl_capped = (r_sl.get("approved") is False) or (float(r_sl.get("scale_factor", 1.0)) < 1.0)
        details["slate_ot_cap"] = bool(sl_capped)
        ok &= bool(sl_capped)
    except Exception as exc:
        details["slate_error"] = str(exc)
        ok = False

    # 4. Depth cap must constrain stake to visible liquidity fraction
    try:
        dec = risk.fractional_kelly_exchange(
            fair_prob=0.68,
            price_prob=0.50,
            commission_rate=0.015,
            market_depth_usd=100.0,
            bankroll_usd=10000.0,
            max_depth_participation=0.25,
        )
        depth_ok = bool(dec.approved) and (dec.stake_fraction <= 0.0025 + 1e-9)
        details["depth_cap_enforced"] = depth_ok
        ok &= depth_ok
    except Exception as exc:
        details["depth_cap_error"] = str(exc)
        ok = False

    for name in ("KELLY_FRACTION", "MAX_SINGLE_BET", "SAME_GAME_CAP", "DRAWDOWN_KILL"):
        if hasattr(risk, name):
            details[name] = getattr(risk, name)

    return {"passed": bool(ok), "details": details}
