"""P0 safety guard and real Gate 6 unit tests."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from nba_pred.gate6_real import evaluate_gate6
from nba_pred.paper import place_paper_bet
from nba_pred.safety_guards import bet_guard
from nba_pred.server import PaperBetRequest, api_paper_bet


def test_sides_blocked_when_unanchored():
    res = bet_guard("h2h", anchor_status="absent", sides_zero_weight=True)
    assert res["allowed"] is False
    assert "sides_zero_weight" in res["reasons"]
    assert "anchor_absent" in res["reasons"]


def test_main_total_blocked_when_stale():
    res = bet_guard("total", anchor_status="stale", sides_zero_weight=False)
    assert res["allowed"] is False
    assert "anchor_stale" in res["reasons"]


def test_alt_total_paper_allowed():
    res = bet_guard("alt_total", anchor_status="absent", sides_zero_weight=True)
    assert res["allowed"] is True
    assert res["reasons"] == []


def test_sides_blocked_even_when_fresh_if_zero_weight():
    res = bet_guard("h2h", anchor_status="fresh", sides_zero_weight=True)
    assert res["allowed"] is False
    assert res["reasons"] == ["sides_zero_weight"]


def test_place_paper_bet_enforces_guard_fail_closed():
    with pytest.raises(PermissionError, match="BET_BLOCKED"):
        place_paper_bet(
            game_id="__nonexistent_game__",
            exchange="kalshi",
            market="h2h",
            selection="home",
            fair_prob=0.65,
            price_prob=0.50,
        )


def test_api_paper_bet_returns_403_when_blocked():
    with pytest.raises(HTTPException) as exc:
        api_paper_bet(
            PaperBetRequest(
                game_id="__nonexistent_game__",
                exchange="kalshi",
                market="h2h",
                selection="home",
                fair_prob=0.65,
                price_prob=0.50,
            )
        )
    assert exc.value.status_code == 403
    assert exc.value.detail["error"] == "BET_BLOCKED"


def test_gate6_is_real():
    r = evaluate_gate6()
    assert r["passed"] is True
    assert r["details"]["paper_only"] is True
    assert r["details"]["fail_closed"] is True
    assert r["details"]["same_game_ot_cap"] is True
    assert r["details"]["slate_ot_cap"] is True
    assert r["details"]["depth_cap_enforced"] is True
