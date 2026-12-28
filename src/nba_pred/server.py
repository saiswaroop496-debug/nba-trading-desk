"""Local FastAPI Institutional NBA Trading Desk UI + Full Model API."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from collectors.live_loop import run_forward_cycle
from nba_lab.core import DATA, ROOT, SESSION, db
from nba_lab.reference import ascii_fold, normalize_player_name, resolve_team_id
from nba_pred import fees
from nba_pred.elasticity import compute_with_without_elasticity
from nba_pred.live_engine import price_live_state
from nba_pred.market import american_to_decimal, decimal_to_implied_prob, devig_power
from nba_pred.market_validation import validate_market_quotes
from nba_pred.microstructure import compute_quote_toxicity, compute_vpin_toxicity
from nba_pred.monitors import run_leakage_and_drift_monitors
from nba_pred.paper import PAPER_ONLY, check_live_execution_allowed, paper_ledger_entries, paper_ledger_summary, place_paper_bet
from nba_pred.pipeline import score_upcoming_slate
from nba_pred.risk import fractional_kelly_exchange
from nba_pred.rl_timing import SHADOW_ONLY as RL_SHADOW_ONLY, recommend_timing_action
from nba_pred.safety_guards import assert_bet_allowed, bet_guard
from nba_pred.self_improve import (
    SELF_IMPROVE_REPORT_PATH,
    load_online_calibrator,
    load_rl_policy,
    run_self_improve_cycle,
)
from nba_pred.simulator import build_player_prop_pmf, simulate_game_possessions

app = FastAPI(title="NBA Quantitative & Exchange Desk")
_DESK_HTML_PATH = Path(__file__).with_name("desk.html")
_OPS_LOCK = threading.Lock()

_WAREHOUSE_TABLES = [
    "dim_teams",
    "dim_players",
    "games",
    "team_game_logs",
    "player_game_logs",
    "availability",
    "daily_odds",
    "market_quotes",
    "exchange_orderbook",
    "live_game_state",
    "lineup_observations",
    "player_stints",
    "lineup_intervals",
    "possessions",
    "shots",
    "openrapm",
    "official_assignments",
    "travel_context",
    "venues",
    "orders",
    "fills",
]


class SimGameRequest(BaseModel):
    home_ppp: float = Field(1.13, ge=0.7, le=1.6)
    away_ppp: float = Field(1.13, ge=0.7, le=1.6)
    expected_pace: float = Field(99.0, ge=80.0, le=120.0)
    pre_margin: float | None = None
    pre_total_reg: float | None = None
    spread_line: float = -3.5
    total_line: float = 224.5
    n_sims: int = Field(4000, ge=500, le=20000)
    seed: int = 42


class SimPropRequest(BaseModel):
    base_minutes: float = Field(32.0, ge=1.0, le=48.0)
    pts_per_min: float = Field(0.70, ge=0.0, le=2.0)
    reb_per_min: float = Field(0.20, ge=0.0, le=1.2)
    ast_per_min: float = Field(0.18, ge=0.0, le=1.2)
    fg3m_per_min: float = Field(0.08, ge=0.0, le=0.6)
    pf_per_min: float = Field(0.07, ge=0.0, le=0.5)
    is_home: bool = True
    pre_margin: float = 0.0
    pre_total_reg: float = 222.0
    expected_pace: float = Field(99.0, ge=80.0, le=120.0)
    vacant_team_minutes: float = Field(0.0, ge=-30.0, le=90.0)
    usage_elasticity: float = Field(0.25, ge=0.0, le=1.0)
    stat: Literal["pts", "reb", "ast", "fg3m", "pra", "minutes"] = "pts"
    line: float = 20.5
    price_over: float | None = Field(None, gt=0.001, lt=0.999)
    price_under: float | None = Field(None, gt=0.001, lt=0.999)
    commission_rate: float = Field(0.015, ge=0.0, le=0.2)
    bankroll: float = Field(10000.0, gt=0.0)
    n_sims: int = Field(4000, ge=500, le=20000)
    seed: int = 42


class DevigRequest(BaseModel):
    prob_a: float | None = Field(None, gt=0.001, lt=0.999)
    prob_b: float | None = Field(None, gt=0.001, lt=0.999)
    american_a: float | None = None
    american_b: float | None = None


class PaperBetRequest(BaseModel):
    game_id: str = Field(..., min_length=1)
    exchange: str = "kalshi"
    market: Literal["h2h", "totals"] = "h2h"
    selection: Literal["home", "away", "over", "under"] = "home"
    fair_prob: float = Field(..., gt=0.001, lt=0.999)
    price_prob: float = Field(..., gt=0.001, lt=0.999)
    bankroll: float = Field(10000.0, gt=0.0)
    commission_rate: float = Field(0.015, ge=0.0, le=0.2)
    disagreement: float = Field(0.0, ge=0.0, le=1.0)
    line: float | None = None


class CollectLiveRequest(BaseModel):
    include_exchange: bool = False
    include_refs: bool = False


class LiveExecuteRequest(BaseModel):
    game_id: str = Field(..., min_length=1)
    exchange: str = "kalshi"
    market: Literal["h2h", "totals"] = "h2h"
    selection: Literal["home", "away", "over", "under"] = "home"
    fair_prob: float = Field(..., gt=0.001, lt=0.999)
    price_prob: float = Field(..., gt=0.001, lt=0.999)
    bankroll: float = Field(10000.0, gt=0.0)
    allow_live_override: bool = False


class ShadowAdvisorRequest(BaseModel):
    edge: float = 0.025
    tau: float = 0.02
    is_dead_ball: bool = True
    max_toxicity: float = 0.35
    snapshots_remaining: int = 2
    has_trade_prints: bool = False
    snapshots: list[dict] = Field(default_factory=list)


def _load_slate_rows() -> list[dict]:
    p = ROOT / "reports" / "upcoming_slate_predictions.json"
    if not p.exists():
        return []
    rows = json.loads(p.read_text(encoding="utf-8"))
    abbr_info: dict[str, tuple[str, str]] = {}
    db_path = DATA / "nba.duckdb"
    if db_path.exists():
        con = db(db_path, read_only=True)
        try:
            for abbr, fn, ar in con.execute("SELECT abbreviation, full_name, arena_name FROM dim_teams").fetchall():
                abbr_info[str(abbr)] = (str(fn), str(ar or ""))
        finally:
            con.close()
    for row in rows:
        row.setdefault("elasticity", [])
        row.setdefault("top_props", [])
        row.setdefault("anchor_status", "absent")
        row.setdefault("anchor_age_minutes", None)
        row.setdefault("sides_zero_weight", True)  # fail closed if missing
        h_ab = str(row.get("home_abbr", ""))
        a_ab = str(row.get("away_abbr", ""))
        row.setdefault("home_name", abbr_info.get(h_ab, (h_ab, ""))[0])
        row.setdefault("away_name", abbr_info.get(a_ab, (a_ab, ""))[0])
        row.setdefault("arena_name", abbr_info.get(h_ab, (h_ab, ""))[1])
        p_h = float(row.get("meta_p_home", 0.5))
        row.setdefault("meta_p_away", round(1.0 - p_h, 4))
        fav_home = p_h >= 0.5
        row.setdefault("favored_abbr", h_ab if fav_home else a_ab)
        row.setdefault("favored_name", row["home_name"] if fav_home else row["away_name"])
        row.setdefault("favored_prob", round(p_h if fav_home else 1.0 - p_h, 4))
        mu_m = float(row.get("m1_mu_margin", 0.0))
        mu_t = float(row.get("m1_mu_total_reg", 222.0))
        row.setdefault("expected_home_pts", round(0.5 * (mu_t + mu_m), 1))
        row.setdefault("expected_away_pts", round(0.5 * (mu_t - mu_m), 1))
    return rows


def _same_game_used_fraction(game_id: str, bankroll: float) -> float:
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return 0.0
    con = db(db_path, read_only=True)
    try:
        used = con.execute(
            "SELECT COALESCE(SUM(requested_stake), 0.0) FROM orders WHERE game_id = ? AND is_paper = TRUE",
            [game_id],
        ).fetchone()[0]
    finally:
        con.close()
    return float(used) / max(bankroll, 1.0)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _DESK_HTML_PATH.read_text(encoding="utf-8")


def _safe_json(path: Path, default: dict | list) -> dict | list:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


@app.get("/api/summary")
def api_summary() -> dict:
    p = ROOT / "reports" / "model_evaluation.json"
    out = _safe_json(p, {})
    return out if isinstance(out, dict) else {}


@app.get("/api/slate")
def api_slate() -> list[dict]:
    return _load_slate_rows()


@app.get("/api/ledger")
def api_ledger() -> dict:
    summary = paper_ledger_summary()
    summary["bets"] = paper_ledger_entries(limit=200)
    return summary


@app.get("/api/live")
def api_live(
    period: int = Query(4, ge=1, le=10),
    clock_sec: float = Query(95.0, ge=0.0, le=720.0),
    home_score: int = Query(104, ge=0),
    away_score: int = Query(102, ge=0),
    pre_margin: float = Query(0.0),
    pre_total: float = Query(222.0),
    target_total_line: float | None = Query(None),
    is_break: bool = Query(True),
    commission_rate: float = Query(0.015, ge=0.0, le=0.2),
    market_price_home: float | None = Query(None, gt=0.001, lt=0.999),
    market_price_over: float | None = Query(None, gt=0.001, lt=0.999),
    bankroll: float = Query(10000.0, gt=0.0),
) -> dict:
    priced = price_live_state(
        period=period,
        clock_seconds=clock_sec,
        home_score=home_score,
        away_score=away_score,
        pregame_mu_margin=pre_margin,
        pregame_mu_total=pre_total,
        target_total_line=target_total_line,
        is_dead_ball_or_break=is_break,
        commission_rate=commission_rate,
    ).__dict__

    adv = 0.0 if priced["quote_safe"] else 0.02
    if market_price_home is not None:
        dec_h = fractional_kelly_exchange(
            priced["fair_home_win_prob"],
            market_price_home,
            commission_rate=commission_rate,
            adverse_selection=adv,
        )
        priced["kelly_home"] = {**dec_h.__dict__, "stake_usd": round(dec_h.stake_fraction * bankroll, 2)}
    if market_price_over is not None:
        dec_o = fractional_kelly_exchange(
            priced["fair_over_prob"],
            market_price_over,
            commission_rate=commission_rate,
            adverse_selection=adv,
        )
        priced["kelly_over"] = {**dec_o.__dict__, "stake_usd": round(dec_o.stake_fraction * bankroll, 2)}
    return priced


@app.get("/api/live-games")
def api_live_games(limit: int = Query(30, ge=1, le=100)) -> list[dict]:
    slate_by_id = {str(r.get("game_id")): r for r in _load_slate_rows()}
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return []
    con = db(db_path, read_only=True)
    try:
        df = con.execute(
            """
            WITH latest AS (
                SELECT l.*,
                       ROW_NUMBER() OVER (PARTITION BY l.game_id ORDER BY l.observed_at DESC, l.known_at DESC) AS rn
                FROM live_game_state l
            )
            SELECT l.game_id, l.period, l.clock_seconds, l.home_score, l.away_score,
                   l.game_status, CAST(l.observed_at AS VARCHAR) AS observed_at,
                   CAST(g.game_date AS VARCHAR) AS game_date,
                   ht.abbreviation AS home_abbr, ht.full_name AS home_name,
                   at_dim.abbreviation AS away_abbr, at_dim.full_name AS away_name
            FROM latest l
            LEFT JOIN games g ON g.game_id = l.game_id
            LEFT JOIN dim_teams ht ON ht.team_id = g.home_team_id
            LEFT JOIN dim_teams at_dim ON at_dim.team_id = g.away_team_id
            WHERE l.rn = 1
            ORDER BY CASE l.game_status WHEN 2 THEN 0 WHEN 1 THEN 1 ELSE 2 END,
                     g.scheduled_start ASC NULLS LAST,
                     l.observed_at DESC
            LIMIT ?
            """,
            [int(limit)],
        ).df()
    finally:
        con.close()

    status_labels = {1: "PREGAME", 2: "LIVE", 3: "FINAL"}
    rows = []
    for r in df.itertuples():
        gid = str(r.game_id)
        sl = slate_by_id.get(gid, {})
        h_ab = r.home_abbr if pd.notna(r.home_abbr) else "?"
        a_ab = r.away_abbr if pd.notna(r.away_abbr) else "?"
        h_nm = r.home_name if pd.notna(r.home_name) else h_ab
        a_nm = r.away_name if pd.notna(r.away_name) else a_ab
        st_code = None if pd.isna(r.game_status) else int(r.game_status)
        rows.append(
            {
                "game_id": gid,
                "game_date": None if pd.isna(r.game_date) else str(r.game_date),
                "matchup": f"{a_ab} @ {h_ab}",
                "full_matchup": f"{a_nm} ({a_ab}) @ {h_nm} ({h_ab})",
                "home_abbr": h_ab,
                "away_abbr": a_ab,
                "home_name": h_nm,
                "away_name": a_nm,
                "period": int(r.period),
                "clock_seconds": float(r.clock_seconds),
                "home_score": int(r.home_score),
                "away_score": int(r.away_score),
                "game_status": st_code,
                "game_status_label": status_labels.get(st_code or 0, "UNKNOWN"),
                "observed_at": str(r.observed_at),
                "pre_margin": sl.get("m1_mu_margin", 0.0),
                "pre_total": sl.get("m1_mu_total_reg", 222.0),
            }
        )
    return rows


@app.get("/api/schedule-verify")
def api_schedule_verify() -> dict:
    """Cross-verify today's & tomorrow's DuckDB schedule (US/Eastern game dates) against live ESPN NBA schedule."""
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    dates = [et_today.isoformat(), (et_today + timedelta(days=1)).isoformat()]
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return {"all_matched": False, "et_today": et_today.isoformat(), "dates": [], "error": "warehouse_missing"}
    con = db(db_path, read_only=True)
    try:
        db_rows = con.execute(
            """
            SELECT CAST(g.game_date AS VARCHAR) AS gd, g.game_id, g.home_team_id, g.away_team_id,
                   h.abbreviation AS h_abbr, h.full_name AS h_name,
                   a.abbreviation AS a_abbr, a.full_name AS a_name,
                   CAST(g.scheduled_start AS VARCHAR) AS start_utc
            FROM games g
            JOIN dim_teams h ON h.team_id = g.home_team_id
            JOIN dim_teams a ON a.team_id = g.away_team_id
            WHERE CAST(g.game_date AS VARCHAR) IN (?, ?)
              AND COALESCE(g.game_type, 'regular_season') IN ('regular_season', 'playoffs', 'play_in', 'cup_final', 'nba_cup')
            ORDER BY g.scheduled_start, g.game_id
            """,
            dates,
        ).fetchall()
    finally:
        con.close()

    by_date_db: dict[str, dict[tuple[str, str], dict]] = {d: {} for d in dates}
    for gd, gid, h_id, a_id, h_ab, h_nm, a_ab, a_nm, st in db_rows:
        by_date_db[str(gd)][(str(a_id), str(h_id))] = {
            "game_id": str(gid),
            "away": f"{a_nm} ({a_ab})",
            "home": f"{h_nm} ({h_ab})",
            "scheduled_start": str(st),
        }

    checks = []
    all_matched = True
    for d in dates:
        espn_pairs: set[tuple[str, str]] = set()
        espn_games: list[str] = []
        espn_error: str | None = None
        try:
            resp = SESSION.get(
                f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d.replace('-', '')}",
                timeout=10,
            )
            resp.raise_for_status()
            for ev in resp.json().get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                comps = comp.get("competitors", [])
                home = next((c for c in comps if c.get("homeAway") == "home"), {})
                away = next((c for c in comps if c.get("homeAway") == "away"), {})
                h_id = resolve_team_id(home.get("team", {}).get("abbreviation"))
                a_id = resolve_team_id(away.get("team", {}).get("abbreviation"))
                if h_id and a_id:
                    espn_pairs.add((a_id, h_id))
                    espn_games.append(str(ev.get("shortName", f"{a_id}@{h_id}")))
        except Exception as exc:
            espn_error = str(exc)
            all_matched = False

        db_pairs = set(by_date_db[d])
        matched = len(db_pairs & espn_pairs) if not espn_error else 0
        exact_ok = (not espn_error) and (db_pairs == espn_pairs)
        if not exact_ok:
            all_matched = False
        checks.append(
            {
                "et_date": d,
                "db_count": len(db_pairs),
                "espn_count": len(espn_pairs) if not espn_error else None,
                "matched_count": matched,
                "exact_match": exact_ok,
                "espn_error": espn_error,
                "games": list(by_date_db[d].values()),
            }
        )

    return {"all_matched": all_matched, "et_today": et_today.isoformat(), "dates": checks}


@app.get("/api/teams")
def api_teams() -> list[dict]:
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return []
    con = db(db_path, read_only=True)
    try:
        df = con.execute(
            "SELECT team_id, abbreviation, full_name, altitude_m, timezone FROM dim_teams ORDER BY abbreviation"
        ).df()
    finally:
        con.close()
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.get("/api/players")
def api_players(
    team_id: str | None = Query(None),
    q: str | None = Query(None),
    min_season: int = Query(2026),
    limit: int = Query(40, ge=1, le=1200),
) -> list[dict]:
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return []
    con = db(db_path, read_only=True)
    try:
        where_clauses = ["p.season >= ?", "p.min > 0", "p.player_id NOT LIKE 'espn:%'"]
        params: list[object] = [int(min_season)]
        where_sql = " AND ".join(where_clauses)
        outer_clauses = ["a.gp >= 1"]
        if team_id:
            outer_clauses.append("a.team_id = ?")
            params.append(str(team_id))
        outer_sql = " AND ".join(outer_clauses)
        sql_limit = 2500 if q else int(limit)
        params.append(int(sql_limit))
        df = con.execute(
            f"""
            WITH agg AS (
                SELECT p.player_id,
                       COALESCE(dp.full_name, p.player_id) AS player_name,
                       COALESCE(
                           CASE WHEN MAX(CAST(dp.is_active AS INTEGER)) = 1 AND ANY_VALUE(dp.team_id) IS NOT NULL
                                THEN ANY_VALUE(dp.team_id) END,
                           ARG_MAX(p.team_id, p.game_date)
                       ) AS team_id,
                       COUNT(*) AS gp,
                       ROUND(AVG(p.min), 2) AS avg_min,
                       ROUND(AVG(p.pts), 2) AS avg_pts,
                       ROUND(AVG(p.reb), 2) AS avg_reb,
                       ROUND(AVG(p.ast), 2) AS avg_ast,
                       ROUND(SUM(p.pts) / NULLIF(SUM(p.min), 0), 4) AS pts_pm,
                       ROUND(SUM(p.reb) / NULLIF(SUM(p.min), 0), 4) AS reb_pm,
                       ROUND(SUM(p.ast) / NULLIF(SUM(p.min), 0), 4) AS ast_pm,
                       ROUND(SUM(p.fg3m) / NULLIF(SUM(p.min), 0), 4) AS fg3m_pm,
                       ROUND(SUM(p.pf) / NULLIF(SUM(p.min), 0), 4) AS pf_pm
                FROM player_game_logs p
                LEFT JOIN dim_players dp ON dp.player_id = p.player_id
                WHERE {where_sql}
                GROUP BY p.player_id, dp.full_name
            )
            SELECT a.player_id, a.player_name, dt.abbreviation AS team_abbr, a.team_id,
                   a.gp, a.avg_min, a.avg_pts, a.avg_reb, a.avg_ast,
                   a.pts_pm, a.reb_pm, a.ast_pm, a.fg3m_pm, a.pf_pm
            FROM agg a
            LEFT JOIN dim_teams dt ON dt.team_id = a.team_id
            WHERE {outer_sql}
            ORDER BY (dt.team_id IS NOT NULL) DESC, (a.gp >= 3) DESC, a.avg_min DESC, a.gp DESC
            LIMIT ?
            """,
            params,
        ).df()
    finally:
        con.close()
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    if q:
        q_raw = q.strip().lower()
        q_fold = ascii_fold(q).strip().lower()
        q_norm = normalize_player_name(q)
        rows = [
            r for r in rows
            if q_fold in ascii_fold(r.get("player_name")).lower()
            or q_raw in str(r.get("player_id", "")).lower()
            or (q_norm and q_norm in normalize_player_name(r.get("player_name")))
        ][:int(limit)]
    return rows


@app.post("/api/sim/game")
def api_sim_game(req: SimGameRequest) -> dict:
    if req.pre_margin is not None and req.pre_total_reg is not None:
        mid_ppp = 0.5 * req.pre_total_reg / req.expected_pace
        half_diff = 0.5 * req.pre_margin / req.expected_pace
        h_ppp = float(np.clip(mid_ppp + half_diff, 0.80, 1.45))
        a_ppp = float(np.clip(mid_ppp - half_diff, 0.80, 1.45))
    else:
        h_ppp, a_ppp = req.home_ppp, req.away_ppp

    sim = simulate_game_possessions(h_ppp, a_ppp, req.expected_pace, n_sims=req.n_sims, seed=req.seed)
    ladder = [
        {
            "line": round(req.total_line + offset, 1),
            "p_over": round(sim.prob_over(req.total_line + offset), 4),
            "p_under": round(1.0 - sim.prob_over(req.total_line + offset), 4),
        }
        for offset in (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0)
    ]
    return {
        "home_ppp": round(h_ppp, 4),
        "away_ppp": round(a_ppp, 4),
        "expected_pace": req.expected_pace,
        "prob_home_win": round(sim.prob_home_win(), 4),
        "prob_cover": round(sim.prob_cover(req.spread_line), 4),
        "prob_over": round(sim.prob_over(req.total_line), 4),
        "prob_ot": round(sim.prob_ot(), 4),
        "mean_home_pts": round(float(np.mean(sim.home_pts)), 2),
        "mean_away_pts": round(float(np.mean(sim.away_pts)), 2),
        "mean_margin": round(float(np.mean(sim.margin)), 2),
        "std_margin": round(float(np.std(sim.margin)), 2),
        "mean_total": round(float(np.mean(sim.total_pts)), 2),
        "std_total": round(float(np.std(sim.total_pts)), 2),
        "total_quantiles": {
            f"p{q}": round(float(np.percentile(sim.total_pts, q)), 1) for q in (10, 25, 50, 75, 90)
        },
        "alt_total_ladder": ladder,
    }


@app.post("/api/sim/prop")
def api_sim_prop(req: SimPropRequest) -> dict:
    mid_ppp = 0.5 * req.pre_total_reg / req.expected_pace
    half_diff = 0.5 * req.pre_margin / req.expected_pace
    h_ppp = float(np.clip(mid_ppp + half_diff, 0.80, 1.45))
    a_ppp = float(np.clip(mid_ppp - half_diff, 0.80, 1.45))

    sim = simulate_game_possessions(h_ppp, a_ppp, req.expected_pace, n_sims=req.n_sims, seed=req.seed)
    pmf = build_player_prop_pmf(
        req.base_minutes,
        req.pts_per_min,
        req.reb_per_min,
        req.ast_per_min,
        req.fg3m_per_min,
        req.pf_per_min,
        sim,
        is_home=req.is_home,
        vacant_team_minutes=req.vacant_team_minutes,
        usage_elasticity=req.usage_elasticity,
        seed=req.seed + 17,
    )

    arr = pmf[req.stat].astype(float)
    p_over = float(np.mean(arr > req.line))
    p_under = float(np.mean(arr < req.line))

    summary_stats = {
        k: {
            "mean": round(float(np.mean(v)), 2),
            "std": round(float(np.std(v)), 2),
            "p25": round(float(np.percentile(v, 25)), 1),
            "p50": round(float(np.percentile(v, 50)), 1),
            "p75": round(float(np.percentile(v, 75)), 1),
        }
        for k, v in pmf.items()
    }

    counts, edges = np.histogram(arr, bins=min(14, max(5, int(np.ptp(arr)) + 1)))
    histogram = [
        {"label": f"{edges[i]:.0f}-{edges[i+1]:.0f}", "prob": round(float(counts[i] / len(arr)), 4)}
        for i in range(len(counts))
    ]

    kelly_over = None
    kelly_under = None
    if req.price_over is not None:
        d = fractional_kelly_exchange(p_over, req.price_over, commission_rate=req.commission_rate)
        kelly_over = {**d.__dict__, "stake_usd": round(d.stake_fraction * req.bankroll, 2)}
    if req.price_under is not None:
        d = fractional_kelly_exchange(p_under, req.price_under, commission_rate=req.commission_rate)
        kelly_under = {**d.__dict__, "stake_usd": round(d.stake_fraction * req.bankroll, 2)}

    return {
        "stat": req.stat,
        "line": req.line,
        "p_over": round(p_over, 4),
        "p_under": round(p_under, 4),
        "summary_stats": summary_stats,
        "histogram": histogram,
        "kelly_over": kelly_over,
        "kelly_under": kelly_under,
    }


@app.get("/api/elasticity")
def api_elasticity(
    team_id: str = Query(...),
    absent_ids: str = Query(...),
    before_date: str = Query("2026-12-01"),
    min_season: int = Query(2024),
    shrinkage_k: float = Query(15.0, ge=1.0, le=100.0),
) -> list[dict]:
    ids = [x.strip() for x in absent_ids.split(",") if x.strip()]
    if not ids:
        return []
    df = compute_with_without_elasticity(
        team_id=team_id,
        absent_player_ids=ids,
        before_date=before_date,
        min_season=min_season,
        shrinkage_k=shrinkage_k,
    )
    if df.empty:
        return []
    df = df.round(4)
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.post("/api/devig")
def api_devig(req: DevigRequest) -> dict:
    if req.american_a is not None and req.american_b is not None:
        try:
            pa = decimal_to_implied_prob(american_to_decimal(req.american_a))
            pb = decimal_to_implied_prob(american_to_decimal(req.american_b))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif req.prob_a is not None and req.prob_b is not None:
        pa, pb = req.prob_a, req.prob_b
    else:
        raise HTTPException(status_code=400, detail="Provide either prob_a/prob_b or american_a/american_b")

    fair_a, fair_b = devig_power(pa, pb)
    return {
        "raw_prob_a": round(pa, 5),
        "raw_prob_b": round(pb, 5),
        "overround": round(pa + pb - 1.0, 5),
        "power_fair_a": round(fair_a, 5),
        "power_fair_b": round(fair_b, 5),
    }


def _venue_eff_commission(exchange: str | None, price_prob: float, side: str = "taker") -> float:
    return fees.expected_fee(exchange, 1.0, price_prob, side=side) / max(float(price_prob), 1e-6)


@app.post("/api/kelly-preview")
def api_kelly_preview(req: PaperBetRequest) -> dict:
    same_used = _same_game_used_fraction(req.game_id, req.bankroll)
    fpc = fees.fee_per_contract(req.exchange, req.price_prob, side="taker")
    eff_comm = _venue_eff_commission(req.exchange, req.price_prob, side="taker")
    dec = fractional_kelly_exchange(
        req.fair_prob,
        req.price_prob,
        commission_rate=eff_comm,
        disagreement=req.disagreement,
        same_game_used=same_used,
        fee_per_contract=fpc,
    )
    guard = bet_guard(req.market, req.game_id)
    ex_norm = (req.exchange or "").strip().lower()
    return {
        **dec.__dict__,
        "fee_model": "polymarket_v3" if ex_norm in ("polymarket", "poly") else "kalshi_nonlinear_v1",
        "effective_commission_rate": round(eff_comm, 6),
        "fee_per_contract": round(fpc, 6),
        "same_game_used": round(same_used, 4),
        "stake_usd": round(dec.stake_fraction * req.bankroll, 2),
        "bet_guard": guard,
    }


@app.post("/api/paper-bet")
def api_paper_bet(req: PaperBetRequest) -> dict:
    try:
        assert_bet_allowed(req.market, req.game_id)
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail={
                "error": "BET_BLOCKED",
                "message": str(exc),
                "game_id": req.game_id,
                "market": req.market,
            },
        ) from exc
    with _OPS_LOCK:
        res = place_paper_bet(
            game_id=req.game_id,
            exchange=req.exchange,
            market=req.market,
            selection=req.selection,
            fair_prob=req.fair_prob,
            price_prob=req.price_prob,
            bankroll=req.bankroll,
            commission_rate=None,
            disagreement=req.disagreement,
            line=req.line,
        )
    res["ledger"] = paper_ledger_summary()
    return res


@app.get("/api/ops/status")
def api_ops_status() -> dict:
    monitor_path = ROOT / "reports" / "monitor_status.json"
    if monitor_path.exists():
        monitor = _safe_json(monitor_path, {})
    else:
        with _OPS_LOCK:
            monitor = run_leakage_and_drift_monitors()

    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return {"monitor": monitor, "table_counts": {}, "live_injuries": [], "exchange_orderbook": []}
    con = db(db_path, read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        table_counts = {
            tbl: (int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]) if tbl in tables else 0)
            for tbl in _WAREHOUSE_TABLES
        }
        inj_df = con.execute(
            """
            SELECT a.game_id, dt.abbreviation AS team_abbr,
                   COALESCE(dp.full_name, a.player_id) AS player_name,
                   a.status, a.reason, a.source_kind,
                   CAST(a.known_at AS VARCHAR) AS known_at,
                   CAST(g.scheduled_start AS VARCHAR) AS scheduled_start
            FROM availability a
            LEFT JOIN dim_teams dt ON dt.team_id = a.team_id
            LEFT JOIN dim_players dp ON dp.player_id = a.player_id
            LEFT JOIN games g ON g.game_id = a.game_id
            WHERE a.known_at IS NOT NULL
            ORDER BY a.known_at DESC
            LIMIT 35
            """
        ).df()
        ob_df = con.execute(
            """
            SELECT exchange, market_ticker, game_id, market, selection, line,
                   best_bid_prob, best_ask_prob, mid_prob, microprice_prob,
                   CAST(observed_at AS VARCHAR) AS observed_at
            FROM exchange_orderbook
            ORDER BY observed_at DESC
            LIMIT 25
            """
        ).df()
    finally:
        con.close()

    return {
        "monitor": monitor,
        "table_counts": table_counts,
        "live_injuries": inj_df.astype(object).where(inj_df.notna(), None).to_dict("records"),
        "exchange_orderbook": ob_df.astype(object).where(ob_df.notna(), None).to_dict("records"),
    }


@app.post("/api/ops/monitor")
def api_ops_monitor() -> dict:
    with _OPS_LOCK:
        return run_leakage_and_drift_monitors()


@app.post("/api/ops/collect-live")
def api_ops_collect_live(req: CollectLiveRequest) -> dict:
    with _OPS_LOCK:
        report = run_forward_cycle(include_exchange=req.include_exchange, include_refs=req.include_refs)
        monitor = run_leakage_and_drift_monitors()
    return {"collect": report, "monitor": monitor}


@app.get("/api/execution-status")
def api_execution_status() -> dict:
    return check_live_execution_allowed()


@app.post("/api/live-execute")
def api_live_execute(req: LiveExecuteRequest) -> dict:
    status = check_live_execution_allowed(allow_live_override=bool(req.allow_live_override))
    if PAPER_ONLY or not status.get("allowed", False):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "PAPER_ONLY_LOCK",
                "message": "Live execution is disabled (fail-closed PAPER_ONLY lock).",
                **status,
            },
        )
    return {"allowed": True, "status": status}


@app.post("/api/shadow-advisor")
def api_shadow_advisor(req: ShadowAdvisorRequest) -> dict:
    tox = compute_quote_toxicity(req.snapshots)
    vpin = compute_vpin_toxicity(has_trade_prints=req.has_trade_prints)
    tox_score = float(tox.get("toxicity_score") or 0.0)
    advice = recommend_timing_action(
        edge=req.edge,
        tau=req.tau,
        is_dead_ball=req.is_dead_ball,
        toxicity_score=tox_score,
        snapshots_remaining=req.snapshots_remaining,
        policy_bundle=load_rl_policy(),
    )
    return {
        "shadow_only": RL_SHADOW_ONLY,
        "toxicity": tox,
        "vpin": vpin,
        "timing_advice": advice,
    }


@app.get("/api/self-improve")
def api_self_improve() -> dict:
    if SELF_IMPROVE_REPORT_PATH.exists():
        try:
            return json.loads(SELF_IMPROVE_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "updated_at_ist": None,
        "rl_agent": load_rl_policy() or {"shadow_only": RL_SHADOW_ONLY, "trained": False, "n_paths": 0, "min_paths": 200},
        "online_calibrator": load_online_calibrator() or {"active": False, "decision": "not_run_yet"},
        "history": [],
    }


@app.post("/api/ops/self-improve")
def api_ops_self_improve() -> dict:
    with _OPS_LOCK:
        return run_self_improve_cycle(trigger_full_retrain=False)


@app.post("/api/ops/predict")
def api_ops_predict() -> dict:
    with _OPS_LOCK:
        rows = score_upcoming_slate(min_season=2027, sim_draws=1500)
    return {"priced_games": len(rows), "slate": rows}


@app.get("/api/cross-book")
def api_cross_book() -> dict:
    res = _safe_json(ROOT / "reports" / "cross_book_diagnostic.json", {"error": "cross_book_diagnostic_missing"})
    return res if isinstance(res, dict) else {"error": "cross_book_diagnostic_invalid"}


@app.get("/api/props-vs-pinnacle")
def api_props_vs_pinnacle() -> dict:
    res = _safe_json(ROOT / "reports" / "props_vs_pinnacle.json", {"error": "props_vs_pinnacle_missing"})
    return res if isinstance(res, dict) else {"error": "props_vs_pinnacle_invalid"}


@app.get("/api/totals-vs-pinnacle")
def api_totals_vs_pinnacle() -> dict:
    res = _safe_json(ROOT / "reports" / "totals_vs_pinnacle.json", {"error": "totals_vs_pinnacle_missing"})
    return res if isinstance(res, dict) else {"error": "totals_vs_pinnacle_invalid"}


@app.get("/api/market-validation")
def api_market_validation() -> dict:
    return validate_market_quotes()


@app.get("/api/gate7b-real")
def api_gate7b_real() -> dict:
    res = _safe_json(ROOT / "reports" / "gate7b_real_replay.json", {"error": "gate7b_real_replay_missing"})
    return res if isinstance(res, dict) else {"error": "gate7b_real_replay_invalid"}


@app.get("/api/onebet-odds")
def api_onebet_odds(limit: int = Query(100, ge=1, le=500)) -> dict:
    db_path = DATA / "nba.duckdb"
    if not db_path.exists():
        return {"rows": [], "total": 0, "settled": 0}
    con = db(db_path, read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "onebet_odds" not in tables:
            return {"rows": [], "total": 0, "settled": 0}
        cols = {r[1] for r in con.execute("PRAGMA table_info('onebet_odds')").fetchall()}
        rule_expr = "settlement_rule" if "settlement_rule" in cols else "NULL AS settlement_rule"
        df = con.execute(
            f"""
            SELECT record_id, CAST(known_at AS VARCHAR) AS known_at, match_text, game_id,
                   market, selection, line, decimal_odds, model_fair_prob, ev_pct,
                   decision, stake_inr, source, settled, result, {rule_expr}
            FROM onebet_odds
            ORDER BY known_at DESC
            LIMIT ?
            """,
            [int(limit)],
        ).df()
        total = int(con.execute("SELECT COUNT(*) FROM onebet_odds").fetchone()[0])
        settled = int(con.execute("SELECT COUNT(*) FROM onebet_odds WHERE COALESCE(settled, FALSE) = TRUE").fetchone()[0])
    finally:
        con.close()
    return {
        "total": total,
        "settled": settled,
        "rows": df.astype(object).where(df.notna(), None).to_dict("records"),
    }
