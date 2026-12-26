"""CLI entrypoint for the NBA Quantitative & Exchange Desk."""
from __future__ import annotations

import argparse
import json

import uvicorn

from nba_pred.elasticity import compute_with_without_elasticity
from nba_pred.live_engine import price_live_state
from nba_pred.monitors import run_leakage_and_drift_monitors
from nba_pred.paper import paper_ledger_summary, place_paper_bet
from nba_pred.pipeline import run_walkforward_evaluation, score_upcoming_slate
from nba_pred.props import evaluate_player_props_oos


def main() -> None:
    p = argparse.ArgumentParser(prog="nba-pred", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Run purged walk-forward training, props OOS, ablation, and 6-gate audit")
    tr.add_argument("--min-season", type=int, default=2019)
    tr.add_argument("--sim-draws", type=int, default=1200)

    pr = sub.add_parser("predict", help="Price tonight's upcoming slate with ASOF injuries, maker quotes, and props")
    pr.add_argument("--min-season", type=int, default=2027)
    pr.add_argument("--sim-draws", type=int, default=3000)

    pe = sub.add_parser("props-eval", help="Run standalone walk-forward player props OOS evaluation")
    pe.add_argument("--min-season", type=int, default=2024)
    pe.add_argument("--max-samples", type=int, default=2000)

    pb = sub.add_parser("paper-bet", help="Size via 0.25x exchange Kelly and log a paper bet into DuckDB")
    pb.add_argument("--game-id", required=True)
    pb.add_argument("--exchange", default="kalshi")
    pb.add_argument("--market", default="h2h")
    pb.add_argument("--selection", default="home")
    pb.add_argument("--fair-prob", type=float, required=True)
    pb.add_argument("--price-prob", type=float, required=True)
    pb.add_argument("--bankroll", type=float, default=10000.0)
    pb.add_argument("--line", type=float, default=None)

    sub.add_parser("ledger", help="Show paper execution ledger and settled ROI")

    lv = sub.add_parser("live-price", help="Price a live game state for passive exchange quoting")
    lv.add_argument("--period", type=int, required=True)
    lv.add_argument("--clock-sec", type=float, required=True)
    lv.add_argument("--home-score", type=int, required=True)
    lv.add_argument("--away-score", type=int, required=True)
    lv.add_argument("--pre-margin", type=float, default=0.0)
    lv.add_argument("--pre-total", type=float, default=224.0)
    lv.add_argument("--line", type=float, default=None)
    lv.add_argument("--break", dest="is_break", action="store_true")

    sv = sub.add_parser("serve", help="Launch the FastAPI trading desk web UI")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)

    sub.add_parser("monitor", help="Run automated leakage scanner and source-drift monitor")

    el = sub.add_parser("elasticity", help="Compute Empirical Bayes with/without teammate elasticity")
    el.add_argument("--team-id", required=True)
    el.add_argument("--absent", nargs="+", required=True)
    el.add_argument("--before-date", default="2026-12-01")

    a = p.parse_args()
    if a.cmd == "train":
        print(json.dumps(run_walkforward_evaluation(min_season=a.min_season, sim_draws=a.sim_draws), indent=2, default=str))
    elif a.cmd == "predict":
        print(json.dumps(score_upcoming_slate(min_season=a.min_season, sim_draws=a.sim_draws), indent=2, default=str))
    elif a.cmd == "props-eval":
        print(json.dumps(evaluate_player_props_oos(min_season=a.min_season, max_eval_samples=a.max_samples), indent=2, default=str))
    elif a.cmd == "paper-bet":
        print(json.dumps(place_paper_bet(
            game_id=a.game_id, exchange=a.exchange, market=a.market, selection=a.selection,
            fair_prob=a.fair_prob, price_prob=a.price_prob, bankroll=a.bankroll, line=a.line,
        ), indent=2))
    elif a.cmd == "ledger":
        print(json.dumps(paper_ledger_summary(), indent=2))
    elif a.cmd == "live-price":
        res = price_live_state(
            period=a.period, clock_seconds=a.clock_sec, home_score=a.home_score, away_score=a.away_score,
            pregame_mu_margin=a.pre_margin, pregame_mu_total=a.pre_total, target_total_line=a.line,
            is_dead_ball_or_break=a.is_break,
        )
        print(json.dumps(res.__dict__, indent=2))
    elif a.cmd == "serve":
        uvicorn.run("nba_pred.server:app", host=a.host, port=a.port, reload=False)
    elif a.cmd == "monitor":
        print(json.dumps(run_leakage_and_drift_monitors(), indent=2))
    elif a.cmd == "elasticity":
        df = compute_with_without_elasticity(team_id=a.team_id, absent_player_ids=a.absent, before_date=a.before_date)
        print(df.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
