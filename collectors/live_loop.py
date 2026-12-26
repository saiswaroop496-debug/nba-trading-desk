"""Bounded forward-collection runner with explicit failure contracts (no silent degradation)."""
from __future__ import annotations

import argparse
import json
import time

from collectors.cdn_live import collect_live_scoreboard
from collectors.exchange_feed import collect_kalshi_nba
from collectors.injury_live import collect_live_injuries
from collectors.referees import collect as collect_refs


def run_forward_cycle(*, include_exchange: bool = False, include_refs: bool = False) -> dict:
    report: dict = {"status": "ok", "failures": [], "results": {}}
    try:
        report["results"]["scoreboard"] = collect_live_scoreboard()
    except Exception as exc:
        report["failures"].append({"collector": "cdn_live", "error": str(exc)})

    try:
        report["results"]["injuries"] = collect_live_injuries()
    except Exception as exc:
        report["failures"].append({"collector": "injury_live", "error": str(exc)})

    if include_refs:
        try:
            report["results"]["referees"] = collect_refs()
        except Exception as exc:
            report["failures"].append({"collector": "referees", "error": str(exc)})

    if include_exchange:
        try:
            report["results"]["kalshi"] = collect_kalshi_nba()
        except Exception as exc:
            report["failures"].append({"collector": "exchange_feed", "error": str(exc)})

    if len(report["failures"]) >= 2:
        report["status"] = "DEGRADED_HALT"
    elif report["failures"]:
        report["status"] = "PARTIAL"
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--interval-sec", type=int, default=60)
    p.add_argument("--exchange", action="store_true")
    p.add_argument("--refs", action="store_true")
    a = p.parse_args()
    for i in range(a.iterations):
        res = run_forward_cycle(include_exchange=a.exchange, include_refs=a.refs)
        print(json.dumps(res, indent=2))
        if res["status"] == "DEGRADED_HALT":
            break
        if i + 1 < a.iterations:
            time.sleep(a.interval_sec)


if __name__ == "__main__":
    main()
