"""1xBet / decimal-odds EV and fractional-Kelly stake helper (INR)."""
from __future__ import annotations

import argparse
import json


def value_bet(
    fair_prob: float,
    decimal_odds: float,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    max_stake_pct: float = 0.02,
    min_ev: float = 0.04,
) -> dict:
    be = 1.0 / float(decimal_odds)
    ev = float(fair_prob) * float(decimal_odds) - 1.0
    b = float(decimal_odds) - 1.0
    kelly = (float(fair_prob) * b - (1.0 - float(fair_prob))) / b if b > 0 else 0.0
    stake_pct = max(0.0, min(kelly * float(kelly_fraction), float(max_stake_pct)))
    stake = int(round(stake_pct * float(bankroll) / 5.0) * 5)
    bet = (ev >= float(min_ev)) and (float(fair_prob) > be) and (stake > 0)
    return {
        "breakeven": round(be, 4),
        "ev_pct": round(ev * 100.0, 2),
        "stake_inr": stake,
        "decision": "BET" if bet else "NO_BET",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fair-prob", type=float, required=True)
    ap.add_argument("--odds", type=float, required=True)
    ap.add_argument("--bankroll", type=float, default=1000.0)
    a = ap.parse_args()
    print(json.dumps(value_bet(a.fair_prob, a.odds, a.bankroll), indent=2))
