"""Fail-closed bet guard (M3 anchor status + sides_zero_weight) enforced at the API layer.

Call ``assert_bet_allowed()`` at the top of ``place_paper_bet`` AND ``POST /api/paper-bet``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SLATE = ROOT / "reports" / "upcoming_slate_predictions.json"

_SIDES = ("h2h", "ml", "moneyline", "money_line", "1x2", "winner", "spread", "handicap", "sides", "ats")
_MAIN_TOTALS = ("total", "totals", "game_total", "over_under", "ou")


def _slate_games() -> list[dict[str, Any]]:
    try:
        data = json.loads(SLATE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else list(data.get("games", []))
    except Exception:
        return []


def bet_guard(
    market: str,
    game_id: str | None = None,
    anchor_status: str | None = None,
    sides_zero_weight: bool | None = None,
) -> dict[str, Any]:
    """Return fail-closed eligibility decision for a market/game."""
    m = (market or "").strip().lower()
    is_sides = any(k in m for k in _SIDES)
    is_alt_total = m.startswith("alt_total") or "alt_totals" in m
    is_main_total = (not is_alt_total) and any(k in m for k in _MAIN_TOTALS)

    slate_entry: dict[str, Any] | None = None
    if game_id is not None:
        for g in _slate_games():
            if str(g.get("game_id")) == str(game_id):
                slate_entry = g
                break
    if slate_entry is not None:
        # Never allow permissive overrides for real slate games with fail-closed restrictions
        s_anchor = slate_entry.get("anchor_status")
        s_szw = slate_entry.get("sides_zero_weight")
        if anchor_status is None or str(s_anchor or "absent").lower() != "fresh":
            anchor_status = s_anchor
        if sides_zero_weight is None or bool(s_szw):
            sides_zero_weight = s_szw

    if anchor_status is None:
        anchor_status = "absent"  # fail closed
    if sides_zero_weight is None:
        sides_zero_weight = True  # fail closed

    reasons: list[str] = []
    if is_sides and bool(sides_zero_weight):
        reasons.append("sides_zero_weight")
    if (is_sides or is_main_total) and str(anchor_status).lower() != "fresh":
        reasons.append(f"anchor_{anchor_status}")

    return {
        "allowed": len(reasons) == 0,
        "reasons": reasons,
        "market": m,
        "game_id": game_id,
        "anchor_status": str(anchor_status),
        "sides_zero_weight": bool(sides_zero_weight),
    }


def assert_bet_allowed(
    market: str,
    game_id: str | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """Raise ``PermissionError`` if ``bet_guard`` blocks the order."""
    res = bet_guard(market, game_id, **kw)
    if not res["allowed"]:
        raise PermissionError(f"BET_BLOCKED: {res['reasons']}")
    return res
