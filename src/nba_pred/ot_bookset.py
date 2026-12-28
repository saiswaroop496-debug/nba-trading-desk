"""OT-aware bookset, hedge, and 1xBet Regular-Time Draw ('X') insurance engine."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BooksetPlan:
    action: str  # BOOKSET_LOCK | BOOKSET_RESCUE | INSURE_X | HOLD
    urgency: str  # HIGH | MEDIUM | LOW
    p_ot: float
    breakeven_x_odds: float
    x_ev_pct: float | None
    hedge_stake: float
    guaranteed_pnl: float
    ot_protected_pnl: float
    summary: str


def compute_ot_bookset_plan(
    *,
    position_type: str,  # "under" | "over" | "home" | "away"
    stake: float,
    entry_odds: float,
    p_ot: float,
    hedge_odds: float | None = None,
    x_odds: float | None = None,
    clock_sec: float | None = None,
    abs_margin: float | None = None,
) -> BooksetPlan:
    """Compute exact bookset/hedge/OT-insurance sizing to protect or lock profit against OT.

    - Full lock-in (arb/bookset): hedge_stake = (stake * entry_odds) / hedge_odds.
      Net PnL either way = stake * entry_odds - stake - hedge_stake.
    - Break-even rescue (if lock-in is negative): hedge_stake = stake / (hedge_odds - 1).
    - 1xBet 'X' (Regular Time Draw) OT insurance: covers original stake if game goes to OT:
      x_stake = stake / (x_odds - 1).
    """
    pos = str(position_type).strip().lower()
    s = max(0.0, float(stake))
    o_ent = max(1.01, float(entry_odds))
    pot = min(max(float(p_ot), 1e-4), 0.9999)
    be_x = round(1.0 / pot, 2)
    x_ev = round((pot * float(x_odds) - 1.0) * 100.0, 2) if (x_odds is not None and x_odds > 1.0) else None

    # Determine OT urgency from live clutch state or pregame P(OT).
    in_clutch = clock_sec is not None and clock_sec <= 240.0 and abs_margin is not None and abs_margin <= 6.0
    if pot >= 0.15 or (in_clutch and pot >= 0.10):
        urgency = "HIGH"
    elif pot >= 0.065 or (in_clutch and pot >= 0.05):
        urgency = "MEDIUM"
    else:
        urgency = "LOW"

    # 1. Check full bookset lock-in on opposite market (e.g., Live Over vs pregame Under)
    if s > 0.0 and hedge_odds is not None and hedge_odds > 1.01:
        o_h = float(hedge_odds)
        lock_stake = (s * o_ent) / o_h
        lock_pnl = (s * o_ent) - s - lock_stake
        if lock_pnl > 0.0:
            return BooksetPlan(
                action="BOOKSET_LOCK",
                urgency=urgency,
                p_ot=pot,
                breakeven_x_odds=be_x,
                x_ev_pct=x_ev,
                hedge_stake=round(lock_stake, 2),
                guaranteed_pnl=round(lock_pnl, 2),
                ot_protected_pnl=round(lock_pnl, 2),
                summary=(
                    f"LOCK PROFIT NOW: Stake {lock_stake:.2f} at {o_h:.2f} to guarantee "
                    f"+{lock_pnl:.2f} regardless of OT."
                ),
            )
        # If Under is at high OT risk and lock_pnl <= 0, check break-even rescue
        if pos == "under" and urgency in ("HIGH", "MEDIUM"):
            rescue_stake = s / (o_h - 1.0)
            upside_pnl = s * (o_ent - 1.0) - rescue_stake
            if upside_pnl > 0.0:
                return BooksetPlan(
                    action="BOOKSET_RESCUE",
                    urgency=urgency,
                    p_ot=pot,
                    breakeven_x_odds=be_x,
                    x_ev_pct=x_ev,
                    hedge_stake=round(rescue_stake, 2),
                    guaranteed_pnl=0.0,
                    ot_protected_pnl=round(upside_pnl, 2),
                    summary=(
                        f"RESCUE UNDER: OT risk {pot*100:.1f}%. Stake {rescue_stake:.2f} on Over @ {o_h:.2f} "
                        f"(0.00 loss if OT/Over hits; +{upside_pnl:.2f} if Under holds)."
                    ),
                )

    # 2. Check 1xBet 'X' (Draw in Regular Time) OT insurance
    if s > 0.0 and x_odds is not None and x_odds > 1.05 and urgency in ("HIGH", "MEDIUM"):
        o_x = float(x_odds)
        x_stake = s / (o_x - 1.0)
        net_if_reg = s * (o_ent - 1.0) - x_stake
        if net_if_reg > 0.0:
            return BooksetPlan(
                action="INSURE_X",
                urgency=urgency,
                p_ot=pot,
                breakeven_x_odds=be_x,
                x_ev_pct=x_ev,
                hedge_stake=round(x_stake, 2),
                guaranteed_pnl=0.0,
                ot_protected_pnl=round(net_if_reg, 2),
                summary=(
                    f"INSURE WITH 'X': Stake {x_stake:.2f} on Regular-Time Draw 'X' @ {o_x:.2f} "
                    f"(0.00 loss if OT happens; +{net_if_reg:.2f} if regulation wins)."
                ),
            )

    return BooksetPlan(
        action="HOLD",
        urgency=urgency,
        p_ot=pot,
        breakeven_x_odds=be_x,
        x_ev_pct=x_ev,
        hedge_stake=0.0,
        guaranteed_pnl=0.0,
        ot_protected_pnl=0.0,
        summary=(
            f"HOLD: P(OT)={pot*100:.1f}% (1xBet 'X' breakeven {be_x:.2f}). "
            + ("Positive 'X' value!" if (x_ev is not None and x_ev > 0) else "No bookset needed yet.")
        ),
    )
