"""1xBet settlement-convention registry. Fail-closed on unknown markets."""
from __future__ import annotations

INCLUDES_OT, REG_ONLY, UNKNOWN = "includes_ot", "regulation_only", "unknown"

RULES: dict[str, str] = {
    # player props include OT per 1xBet rules
    "player_points": INCLUDES_OT,
    "player_rebounds": INCLUDES_OT,
    "player_assists": INCLUDES_OT,
    "player_pra": INCLUDES_OT,
    "player_threes": INCLUDES_OT,
    # 2-way winner + full-game default include OT
    "h2h": INCLUDES_OT,
    "winner_2way": INCLUDES_OT,
    "total": INCLUDES_OT,
    "handicap": INCLUDES_OT,
    # regulation-only family
    "1x2_regular_time": REG_ONLY,
    "winner_regular_time": REG_ONLY,
    "total_regular_time": REG_ONLY,
    "handicap_regular_time": REG_ONLY,
    "q4_total": REG_ONLY,
    "q4_handicap": REG_ONLY,
    "1h_total": REG_ONLY,
    "1h_handicap": REG_ONLY,
}


def resolve_rule(market_key: str) -> str:
    """Return settlement convention for a 1xBet market key, or UNKNOWN."""
    return RULES.get(str(market_key).strip().lower(), UNKNOWN)


def assert_rule_known(market_key: str) -> str:
    """Fail closed if the market's 1xBet settlement period is not registered."""
    rule = resolve_rule(market_key)
    if rule == UNKNOWN:
        raise PermissionError(
            f"UNKNOWN_SETTLEMENT_RULE: '{market_key}'. "
            "Read the 1xBet market header, add it to RULES, then retry."
        )
    return rule


def model_prob_for_market(
    market_key: str,
    *,
    p_reg: float | None,
    p_with_ot: float | None,
) -> float:
    """Pick the probability matching the market's settlement period.

    Caller must supply BOTH; never silently substitute.
    """
    rule = assert_rule_known(market_key)
    if p_reg is None or p_with_ot is None:
        raise ValueError("both regulation-only and with-OT probs required")
    return float(p_reg if rule == REG_ONLY else p_with_ot)


def draw_prob_regular_time(
    margin_pmf,
    mu_margin: float = 0.0,
    sigma_margin: float | None = None,
    spread: float | None = None,
) -> float:
    """P(X) in 1xBet 3-way regular time == P(tie at regulation) == P(OT)."""
    return float(margin_pmf.p_ot(mu_margin, sigma_margin=sigma_margin, spread=spread))
