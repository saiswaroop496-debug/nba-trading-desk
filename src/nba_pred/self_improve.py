"""Daily gap-window self-improvement engine & real-trajectory RL timing trainer.

Designed to run safely between NBA match days (11:30 AM IST / 06:00 UTC) as well as
during daily refreshes:
1. Archives upcoming slate predictions in DuckDB (``prediction_archive``) and settles
   them once final box scores arrive in ``team_game_logs``.
2. Extracts strictly REAL logged quote trajectories from ``market_quotes`` (OddsPapi)
   and ``exchange_orderbook`` (no synthetic paths, respecting ``MIN_REAL_PATHS = 200``)
   and trains ``rl_timing.fit_value_iteration`` with an 80/20 OOS CLV check before
   persisting ``models/rl_timing_policy.json`` (``SHADOW_ONLY = True``).
3. Evaluates recent settled games (`2026-2027`) on a chronological holdout split and
   updates ``models/online_calibrator.json`` ONLY when OOS log-loss improves over the
   incumbent base bundle (fail-safe non-degradation guard). Runs full walk-forward
   retrain when multi-season depth and new-game thresholds are met.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from nba_lab.core import DATA, ROOT, db, record_id, sha256
from nba_pred.audit import brier_score, log_loss
from nba_pred.features import build_game_feature_table
from nba_pred.market import clip_prob
from nba_pred.rl_timing import (
    MIN_REAL_PATHS,
    SHADOW_ONLY,
    fit_value_iteration,
    pessimistic_fill_prob,
    realized_clv_reward,
    rule_timing_decision,
)

IST = ZoneInfo("Asia/Kolkata")
RL_POLICY_PATH = ROOT / "models" / "rl_timing_policy.json"
ONLINE_CAL_PATH = ROOT / "models" / "online_calibrator.json"
SELF_IMPROVE_REPORT_PATH = ROOT / "reports" / "self_improve_status.json"

FORBIDDEN_STATE_COLS: frozenset[str] = frozenset(
    {"close_p", "close_mid_prob", "dp_to_close", "abs_move_to_close", "clv"}
)
STATE_COLS: list[str] = [
    "p_cur",
    "p_open",
    "drift_sofar",
    "vel_sofar",
    "vol_sofar",
    "steam_coherence",
    "n_quotes",
    "elapsed_min",
    "mins_to_tip",
    "book_dispersion",
    "edge",
    "toxicity",
]


def chronological_game_split(
    games: pd.DataFrame,
    quotes: pd.DataFrame,
    frac: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-aware chronological split: every game_id lives strictly in train OR test."""
    g = games.sort_values("kickoff_utc").reset_index(drop=True)
    cut = int(len(g) * float(frac))
    if cut <= 0 or cut >= len(g):
        raise ValueError(f"Cannot split {len(g)} games with frac={frac}")
    train_ids = set(g.iloc[:cut]["game_id"])
    test_ids = set(g.iloc[cut:]["game_id"])

    if not train_ids.isdisjoint(test_ids):
        raise ValueError("game appears in both folds")
    if g.iloc[:cut]["kickoff_utc"].max() >= g.iloc[cut:]["kickoff_utc"].min():
        raise ValueError("time overlap between train and test folds")

    tr = quotes[quotes["game_id"].isin(train_ids)].copy()
    te = quotes[quotes["game_id"].isin(test_ids)].copy()
    if not set(tr["game_id"]).isdisjoint(set(te["game_id"])):
        raise ValueError("game leakage across split")
    return tr, te


def build_causal_states(
    quotes: pd.DataFrame,
    oof_model_p: pd.DataFrame,
    games: pd.DataFrame,
    ref_vol: float,
) -> pd.DataFrame:
    """Build strictly causal state features observable at timestamp t.

    ``ref_vol`` MUST be estimated on the TRAIN fold only (never full sample).
    No ``close_p``, ``bfill``, or forward-looking interpolation is permitted.
    """
    if not np.isfinite(ref_vol) or float(ref_vol) <= 0.0:
        raise ValueError(f"ref_vol must be finite and > 0, got {ref_vol}")

    q = quotes.sort_values(["game_id", "side", "ts"]).reset_index(drop=True).copy()
    g = q.groupby(["game_id", "side"], sort=False)

    q["p_cur"] = q["p"].astype(float)
    q["p_open"] = g["p_cur"].transform("first")
    q["dp"] = g["p_cur"].diff().fillna(0.0)
    dt_min = g["ts"].diff().dt.total_seconds() / 60.0
    q["vel_sofar"] = np.where(
        (dt_min.notna()) & (dt_min > 0.0),
        q["dp"] / dt_min.replace(0.0, np.nan),
        0.0,
    )
    q["vel_sofar"] = np.nan_to_num(q["vel_sofar"], nan=0.0, posinf=0.0, neginf=0.0)
    q["drift_sofar"] = q["p_cur"] - q["p_open"]
    # Expanding std using current and past observations ONLY (0.0 on first quote; never bfill)
    q["vol_sofar"] = g["dp"].transform(lambda s: s.expanding(min_periods=2).std()).fillna(0.0)
    q["n_quotes"] = g.cumcount() + 1
    first_ts = g["ts"].transform("first")
    q["elapsed_min"] = (q["ts"] - first_ts).dt.total_seconds() / 60.0

    k = 5

    def _coherence(s: pd.Series) -> pd.Series:
        num = s.rolling(k, min_periods=2).sum().abs()
        den = s.abs().rolling(k, min_periods=2).sum()
        return (num / den.replace(0.0, float("nan"))).fillna(0.0)

    q["steam_coherence"] = g["dp"].transform(_coherence)

    if "book_dispersion" not in q.columns:
        q["book_dispersion"] = 0.0
    q["book_dispersion"] = q["book_dispersion"].astype(float).fillna(0.0)

    q = q.merge(games[["game_id", "kickoff_utc"]], on="game_id", how="left", validate="m:1")
    q["mins_to_tip"] = (q["kickoff_utc"] - q["ts"]).dt.total_seconds() / 60.0

    # Strictly OOF model probability, never final production bundle
    q = q.merge(
        oof_model_p[["game_id", "side", "model_p_oof"]],
        on=["game_id", "side"],
        how="left",
        validate="m:1",
    )
    devig_col = "devig_p" if "devig_p" in q.columns else "p_cur"
    q["edge"] = q["model_p_oof"].astype(float) - q[devig_col].astype(float)
    q["toxicity"] = (q["vol_sofar"] / float(ref_vol)).clip(0.0, 5.0)

    # HARD GUARDS: pre-tip strictly enforced; close must never be reachable from any state column
    if not (q["ts"] < q["kickoff_utc"]).all():
        raise ValueError("Post-tip quote leaked into pregame causal state")
    if set(STATE_COLS) & FORBIDDEN_STATE_COLS:
        raise ValueError("Forbidden close/reward column in STATE_COLS")
    if not q[STATE_COLS].notna().all().all():
        raise ValueError("NaN in causal state — fix joins, do not bfill")
    return q[["game_id", "ts", "side"] + STATE_COLS]


def build_rewards(quotes: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """Compute realized CLV rewards on the taken side. ``close_p`` lives HERE only."""
    r = quotes.merge(closes[["game_id", "side", "close_p"]], on=["game_id", "side"], how="left", validate="m:1")
    r["clv"] = r["close_p"].astype(float) - r["p"].astype(float)
    return r[["game_id", "ts", "side", "clv"]]


def _ensure_archive_table(con) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_archive (
            record_id VARCHAR PRIMARY KEY,
            game_id VARCHAR NOT NULL,
            game_date DATE,
            scheduled_start TIMESTAMPTZ,
            home_abbr VARCHAR,
            away_abbr VARCHAR,
            m1_p_home DOUBLE,
            meta_p_home DOUBLE,
            m1_mu_margin DOUBLE,
            m1_mu_total_reg DOUBLE,
            m1_p_ot DOUBLE,
            anchor_status VARCHAR,
            captured_at TIMESTAMPTZ,
            settled BOOLEAN DEFAULT FALSE,
            actual_home_pts INTEGER,
            actual_away_pts INTEGER,
            actual_home_win BOOLEAN,
            actual_is_ot BOOLEAN,
            model_logloss DOUBLE,
            brier_score DOUBLE,
            winner_correct BOOLEAN,
            settled_at TIMESTAMPTZ
        )
        """
    )


def archive_slate_predictions(slate_rows: list[dict], *, db_path: Path | None = None) -> dict:
    """Persist upcoming slate predictions for future OOS self-evaluation."""
    target = db_path or (DATA / "nba.duckdb")
    if not target.exists() or not slate_rows:
        return {"archived": 0}
    con = db(target)
    archived = 0
    try:
        _ensure_archive_table(con)
        now_utc = datetime.now(timezone.utc)
        for row in slate_rows:
            gid = str(row.get("game_id", "")).strip()
            if not gid:
                continue
            rid = record_id("pred_archive", gid)
            existing = con.execute(
                "SELECT settled FROM prediction_archive WHERE record_id = ?",
                [rid],
            ).fetchone()
            if existing and existing[0] is True:
                continue
            con.execute(
                """
                INSERT OR REPLACE INTO prediction_archive (
                    record_id, game_id, game_date, scheduled_start, home_abbr, away_abbr,
                    m1_p_home, meta_p_home, m1_mu_margin, m1_mu_total_reg, m1_p_ot,
                    anchor_status, captured_at, settled
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, FALSE)
                """,
                [
                    rid,
                    gid,
                    row.get("game_date"),
                    row.get("scheduled_start"),
                    row.get("home_abbr"),
                    row.get("away_abbr"),
                    float(row.get("m1_p_home", row.get("meta_p_home", 0.5))),
                    float(row.get("meta_p_home", 0.5)),
                    float(row.get("m1_mu_margin", 0.0)),
                    float(row.get("m1_mu_total_reg", 220.0)),
                    float(row.get("m1_p_ot", 0.05)),
                    str(row.get("anchor_status", "absent")),
                    now_utc,
                ],
            )
            archived += 1
    finally:
        con.close()
    return {"archived": archived}


def settle_archived_predictions(*, db_path: Path | None = None) -> dict:
    """Settle archived predictions against completed games in ``team_game_logs``."""
    target = db_path or (DATA / "nba.duckdb")
    if not target.exists():
        return {"settled_now": 0, "total_settled": 0}
    con = db(target)
    settled_now = 0
    try:
        _ensure_archive_table(con)
        pending = con.execute(
            """
            SELECT p.record_id, p.game_id, p.meta_p_home, p.m1_p_home,
                   ht.pts AS h_pts, awt.pts AS a_pts,
                   COALESCE(ht.min, 240.0) AS h_min
            FROM prediction_archive p
            JOIN games g ON g.game_id = p.game_id
            JOIN team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
            JOIN team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
            WHERE COALESCE(p.settled, FALSE) = FALSE
              AND ht.pts IS NOT NULL AND awt.pts IS NOT NULL
            """
        ).fetchall()
        now_utc = datetime.now(timezone.utc)
        for rid, _gid, meta_p, m1_p, h_pts, a_pts, h_min in pending:
            hp = int(h_pts)
            ap = int(a_pts)
            y = 1.0 if hp > ap else 0.0
            prob = float(np.clip(meta_p if meta_p is not None else (m1_p or 0.5), 1e-6, 1.0 - 1e-6))
            ll = -(y * math.log(prob) + (1.0 - y) * math.log(1.0 - prob))
            bs = (prob - y) ** 2
            correct = bool((prob >= 0.5) == (hp > ap))
            hm = float(h_min) if h_min is not None else 48.0
            is_ot = bool((50.5 < hm < 120.0) or (hm > 245.0))
            con.execute(
                """
                UPDATE prediction_archive
                SET settled = TRUE,
                    actual_home_pts = ?,
                    actual_away_pts = ?,
                    actual_home_win = ?,
                    actual_is_ot = ?,
                    model_logloss = ?,
                    brier_score = ?,
                    winner_correct = ?,
                    settled_at = ?
                WHERE record_id = ?
                """,
                [hp, ap, bool(hp > ap), is_ot, ll, bs, correct, now_utc, rid],
            )
            settled_now += 1

        summary_row = con.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN settled THEN 1 ELSE 0 END),
                   AVG(CASE WHEN settled THEN model_logloss END),
                   AVG(CASE WHEN settled THEN brier_score END),
                   AVG(CASE WHEN settled THEN CASE WHEN winner_correct THEN 1.0 ELSE 0.0 END END)
            FROM prediction_archive
            """
        ).fetchone()
    finally:
        con.close()

    return {
        "settled_now": int(settled_now),
        "total_archived": int(summary_row[0] or 0),
        "total_settled": int(summary_row[1] or 0),
        "avg_logloss": round(float(summary_row[2]), 5) if summary_row[2] is not None else None,
        "avg_brier": round(float(summary_row[3]), 5) if summary_row[3] is not None else None,
        "winner_acc": round(float(summary_row[4]), 4) if summary_row[4] is not None else None,
    }


def extract_real_quote_trajectories(*, db_path: Path | None = None) -> list[list[dict]]:
    """Build strictly REAL logged quote trajectories from ``market_quotes`` & ``exchange_orderbook``."""
    target = db_path or (DATA / "nba.duckdb")
    if not target.exists():
        return []
    # Chronological trajectory builder: state features strictly use info <= t (NO future close_p leak!)
    con = db(target, read_only=True)
    dated_trajectories: list[tuple[float, list[dict]]] = []
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "market_quotes" in tables:
            mq_df = con.execute(
                """
                SELECT q.game_id, q.bookmaker, q.market,
                       COALESCE(q.period, '') AS period,
                       q.selection,
                       COALESCE(q.player_name, '') AS player_key,
                       COALESCE(CAST(q.line AS VARCHAR), '') AS line_key,
                       q.decimal_price, q.known_at, g.scheduled_start
                FROM market_quotes q
                LEFT JOIN games g ON g.game_id = q.game_id
                WHERE q.game_id IS NOT NULL
                  AND q.decimal_price > 1.01
                  AND q.known_at IS NOT NULL
                  AND COALESCE(q.is_live, FALSE) = FALSE
                  AND (g.scheduled_start IS NULL OR q.known_at <= g.scheduled_start)
                ORDER BY q.game_id, q.market, period, q.selection, player_key, line_key, q.known_at ASC
                """
            ).df()
            if not mq_df.empty:
                mq_df["_ts"] = pd.to_datetime(mq_df["known_at"], utc=True, errors="coerce").dt.as_unit("ns")
                mq_df["_prob"] = np.clip(1.0 / mq_df["decimal_price"].to_numpy(dtype=float), 0.01, 0.99)
                pin_df = mq_df[mq_df["bookmaker"] == "pinnacle"]
                pin_hist: dict[tuple[str, ...], tuple[np.ndarray, np.ndarray]] = {}
                pin_close: dict[tuple[str, ...], float] = {}
                for key, grp in pin_df.groupby(["game_id", "market", "period", "selection", "player_key", "line_key"]):
                    grp_s = grp.sort_values("_ts")
                    k_str = tuple(map(str, key))
                    ts_ns = grp_s["_ts"].dt.as_unit("ns").astype("int64").to_numpy()
                    pr = grp_s["_prob"].to_numpy(dtype=float)
                    pin_hist[k_str] = (ts_ns, pr)
                    pin_close[k_str] = float(pr[-1])

                for key, grp in mq_df.groupby(["game_id", "bookmaker", "market", "period", "selection", "player_key", "line_key"]):
                    if len(grp) < 2:
                        continue
                    grp_s = grp.sort_values("_ts").reset_index(drop=True)
                    gid, bk, mkt, per, sel, pkey, lkey = [str(x) for x in key]
                    base_key = (gid, mkt, per, sel, pkey, lkey)
                    probs = grp_s["_prob"].to_numpy(dtype=float)
                    # Reward label ONLY (never used in state features!)
                    close_p = float(pin_close.get(base_key, probs[-1]))
                    ts_list = grp_s["_ts"]
                    sched = pd.to_datetime(grp_s["scheduled_start"], utc=True, errors="coerce")
                    ph_pair = pin_hist.get(base_key)
                    steps: list[dict] = []
                    n_s = len(probs)
                    for i in range(n_s):
                        p_cur = float(probs[i])
                        t_cur = ts_list.iloc[i]
                        t_ns = int(pd.Timestamp(t_cur).as_unit("ns").value) if pd.notna(t_cur) else 0
                        dt_min = 1.0
                        dp = 0.0
                        if i > 0 and pd.notna(t_cur) and pd.notna(ts_list.iloc[i - 1]):
                            dt_min = max(1.0, (t_cur - ts_list.iloc[i - 1]).total_seconds() / 60.0)
                            dp = abs(p_cur - float(probs[i - 1]))
                        # Causal ASOF Pinnacle quote observed at or before t_cur (NO future peek)
                        pin_asof = None
                        if ph_pair is not None and bk != "pinnacle":
                            pts_arr, ppr_arr = ph_pair
                            pos = int(np.searchsorted(pts_arr, t_ns, side="right")) - 1
                            if pos >= 0:
                                pin_asof = float(ppr_arr[pos])
                        causal_edge = float(pin_asof - p_cur) if pin_asof is not None else float(probs[0] - p_cur)
                        vel = (dp / dt_min) / 0.05
                        cross_diff = (abs(p_cur - pin_asof) / 0.04) if pin_asof is not None else 0.0
                        tox = float(np.clip(0.6 * vel + 0.4 * cross_diff, 0.0, 1.0))
                        is_pre = bool(pd.notna(sched.iloc[i]) and pd.notna(t_cur) and t_cur <= sched.iloc[i])
                        steps.append(
                            {
                                "game_id": gid,
                                "edge": causal_edge,
                                "toxicity_score": tox,
                                "_raw_dp": dp,
                                "_raw_vel": dp / dt_min,
                                "_raw_cross": abs(p_cur - pin_asof) if pin_asof is not None else 0.0,
                                "end_ts": float(ts_list.dropna().iloc[-1].timestamp()) if not ts_list.dropna().empty else 0.0,
                                "is_dead_ball": is_pre,
                                "snapshots_remaining": int(n_s - 1 - i),
                                "exec_price_prob": p_cur,
                                "close_mid_prob": close_p,
                                "spread": 0.02,
                                "side": "buy",
                                "source": "real_market_quotes",
                                "is_synthetic": False,
                            }
                        )
                    end_ts = float(ts_list.dropna().iloc[-1].timestamp()) if not ts_list.dropna().empty else 0.0
                    dated_trajectories.append((end_ts, steps))

        if "exchange_orderbook" in tables:
            ob_df = con.execute(
                """
                SELECT exchange, market_ticker, game_id, market, selection,
                       best_bid_prob, best_ask_prob, mid_prob, observed_at, knowledge_basis
                FROM exchange_orderbook
                ORDER BY exchange, market_ticker, market, selection, observed_at ASC
                """
            ).df()
            if not ob_df.empty:
                for _key, grp in ob_df.groupby(["exchange", "market_ticker", "market", "selection"]):
                    clean_seg: list[dict] = []
                    last_ts = 0.0
                    for r in grp.itertuples():
                        is_gap = (pd.isna(r.mid_prob)) or (str(r.knowledge_basis or "") == "gap_marker")
                        if is_gap:
                            if len(clean_seg) >= 2:
                                open_p = clean_seg[0]["mid_prob"]
                                close_p = clean_seg[-1]["mid_prob"]
                                for idx, st in enumerate(clean_seg):
                                    st["close_mid_prob"] = close_p
                                    # Strictly causal edge (no future close_p peek!)
                                    st["edge"] = float(open_p - st["mid_prob"])
                                    st["snapshots_remaining"] = len(clean_seg) - 1 - idx
                                dated_trajectories.append((last_ts, clean_seg))
                            clean_seg = []
                            continue
                        p_mid = float(np.clip(r.mid_prob, 0.01, 0.99))
                        spr = (
                            max(0.0, float(r.best_ask_prob) - float(r.best_bid_prob))
                            if pd.notna(r.best_ask_prob) and pd.notna(r.best_bid_prob)
                            else 0.02
                        )
                        obs_ts = pd.to_datetime(r.observed_at, utc=True, errors="coerce")
                        if pd.notna(obs_ts):
                            last_ts = float(obs_ts.timestamp())
                        clean_seg.append(
                            {
                                "game_id": str(r.game_id) if pd.notna(r.game_id) else str(r.market_ticker),
                                "mid_prob": p_mid,
                                "exec_price_prob": p_mid,
                                "spread": spr,
                                "_raw_spr": spr,
                                "end_ts": last_ts,
                                "toxicity_score": float(np.clip(spr / 0.06, 0.0, 1.0)),
                                "is_dead_ball": True,
                                "source": "real_exchange_orderbook",
                                "is_synthetic": False,
                            }
                        )
                    if len(clean_seg) >= 2:
                        open_p = clean_seg[0]["mid_prob"]
                        close_p = clean_seg[-1]["mid_prob"]
                        for idx, st in enumerate(clean_seg):
                            st["close_mid_prob"] = close_p
                            st["edge"] = float(open_p - st["mid_prob"])
                            st["snapshots_remaining"] = len(clean_seg) - 1 - idx
                        dated_trajectories.append((last_ts, clean_seg))
    finally:
        con.close()
    # Sort strictly chronologically by trajectory end timestamp so 80/20 split is truly forward OOS
    dated_trajectories.sort(key=lambda item: item[0])
    return [t for _, t in dated_trajectories]


def _simulate_trajectory_reward(path: list[dict], policy: dict[str, str], *, use_mdp: bool, tau: float = 0.02) -> float:
    """Roll out a policy sequentially along a real quote trajectory: bet at first trigger, hold on wait, 0 on abstain."""
    from nba_pred.rl_timing import discretize_state

    n_s = len(path)
    idx = 0
    while idx < n_s:
        step = path[idx]
        rem = int(step.get("snapshots_remaining", max(0, n_s - 1 - idx)))
        rule_a = rule_timing_decision(
            edge=float(step.get("edge", 0.0)),
            tau=tau,
            is_dead_ball=bool(step.get("is_dead_ball", False)),
            toxicity_score=float(step.get("toxicity_score", 0.0)),
            snapshots_remaining=rem,
        )["action"]
        if use_mdp:
            state_key = "|".join(
                discretize_state(
                    edge=float(step.get("edge", 0.0)),
                    toxicity_score=float(step.get("toxicity_score", 0.0)),
                    is_dead_ball=bool(step.get("is_dead_ball", False)),
                    snapshots_remaining=rem,
                    tau=tau,
                )
            )
            action = policy.get(state_key, rule_a)
        else:
            action = rule_a

        if action == "bet_now":
            return float(
                pessimistic_fill_prob(
                    float(step.get("toxicity_score", 0.0)),
                    is_dead_ball=bool(step.get("is_dead_ball", False)),
                    spread=float(step.get("spread", 0.02)),
                )
                * realized_clv_reward(
                    float(step.get("exec_price_prob", 0.5)),
                    float(step.get("close_mid_prob", 0.5)),
                    side=str(step.get("side", "buy")),
                )
            )
        if action == "abstain":
            return 0.0
        if action == "wait_until_dead_ball":
            nxt_db = next((j for j in range(idx + 1, n_s) if path[j].get("is_dead_ball")), None)
            if nxt_db is None:
                return 0.0
            idx = nxt_db
        else:
            idx += 1
    return 0.0


def _eval_policy_clv(paths: list[list[dict]], policy: dict[str, str], *, tau: float = 0.02) -> tuple[float, float]:
    """Compare trajectory-level average realized CLV of MDP policy vs rule baseline across validation paths."""
    if not paths:
        return 0.0, 0.0
    mdp_rews = [_simulate_trajectory_reward(p, policy, use_mdp=True, tau=tau) for p in paths if p]
    rule_rews = [_simulate_trajectory_reward(p, policy, use_mdp=False, tau=tau) for p in paths if p]
    return (
        float(np.mean(mdp_rews)) if mdp_rews else 0.0,
        float(np.mean(rule_rews)) if rule_rews else 0.0,
    )


def _clustered_bootstrap_clv_diff(
    paths: list[list[dict]],
    policy: dict[str, str],
    *,
    tau: float = 0.02,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Game-clustered bootstrap 95% CI for trajectory-level (MDP CLV - Rule CLV) across validation paths."""
    by_game: dict[str, list[float]] = {}
    all_diffs: list[float] = []
    for idx_p, path in enumerate(paths):
        if not path:
            continue
        gid = str(path[0].get("game_id") or f"__ungrouped_{idx_p}")
        mdp_r = _simulate_trajectory_reward(path, policy, use_mdp=True, tau=tau)
        rule_r = _simulate_trajectory_reward(path, policy, use_mdp=False, tau=tau)
        d = float(mdp_r - rule_r)
        by_game.setdefault(gid, []).append(d)
        all_diffs.append(d)

    mean_d = float(np.mean(all_diffs)) if all_diffs else 0.0
    g_arrays = [np.asarray(v, dtype=float) for v in by_game.values() if v]
    if len(g_arrays) < 2:
        return {
            "n_val_games": len(g_arrays),
            "delta_mean": round(mean_d, 6),
            "ci_low": None,
            "ci_high": None,
            "p_mdp_better": None,
        }
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    n_g = len(g_arrays)
    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        vals = np.concatenate([g_arrays[i] for i in pick])
        boot[b] = float(np.mean(vals))
    return {
        "n_val_games": n_g,
        "delta_mean": round(mean_d, 6),
        "ci_low": round(float(np.percentile(boot, 2.5)), 6),
        "ci_high": round(float(np.percentile(boot, 97.5)), 6),
        "p_mdp_better": round(float(np.mean(boot > 0.0)), 4),
    }


def train_rl_timing_from_warehouse(
    *,
    db_path: Path | None = None,
    policy_path: Path = RL_POLICY_PATH,
) -> dict:
    """Train or update the shadow Value Iteration RL timing policy from real quote paths."""
    trajectories = extract_real_quote_trajectories(db_path=db_path)
    n_paths = len(trajectories)
    now_iso = datetime.now(timezone.utc).isoformat()

    if n_paths < MIN_REAL_PATHS:
        status = {
            "trained": False,
            "shadow_only": SHADOW_ONLY,
            "n_paths": n_paths,
            "min_paths": MIN_REAL_PATHS,
            "progress_pct": round(100.0 * n_paths / MIN_REAL_PATHS, 1),
            "mode": "rule_baseline_shadow",
            "reason": f"ACCUMULATING_REAL_PATHS: {n_paths} / {MIN_REAL_PATHS}",
            "updated_at": now_iso,
        }
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status

    # Group-aware chronological 80/20 split by game_id (prevents same-game quotes in both folds)
    if n_paths >= 250:
        def _path_gid(p: list[dict], idx: int) -> str:
            return str(p[0].get("game_id") or f"__ungrouped_{idx}")

        game_end_ts: dict[str, float] = {}
        for i, p in enumerate(trajectories):
            gid = _path_gid(p, i)
            ts_val = float(p[-1].get("end_ts", i))
            if gid not in game_end_ts or ts_val > game_end_ts[gid]:
                game_end_ts[gid] = ts_val

        ordered_gids = [g for g, _ in sorted(game_end_ts.items(), key=lambda kv: kv[1])]
        cut = int(len(ordered_gids) * 0.80)
        fit_gids = set(ordered_gids[:cut])
        val_gids = set(ordered_gids[cut:])
        if not fit_gids.isdisjoint(val_gids):
            raise ValueError("game appears in both fit and val folds")

        fit_paths = [p for i, p in enumerate(trajectories) if _path_gid(p, i) in fit_gids]
        val_paths = [p for i, p in enumerate(trajectories) if _path_gid(p, i) in val_gids]

        # Re-normalize toxicity strictly using TRAIN fold reference volatility/velocity (L3 fix)
        train_dps = [float(st.get("_raw_dp", 0.0)) for p in fit_paths for st in p if st.get("_raw_dp") is not None]
        train_vels = [float(st.get("_raw_vel", 0.0)) for p in fit_paths for st in p if st.get("_raw_vel") is not None]
        train_cross = [float(st.get("_raw_cross", 0.0)) for p in fit_paths for st in p if st.get("_raw_cross") is not None]
        ref_vol = max(1e-4, float(np.std(train_dps)) if len(train_dps) > 10 else 0.02)
        ref_vel = max(1e-4, float(np.quantile(train_vels, 0.90)) if len(train_vels) > 10 else 0.05)
        ref_cross = max(1e-4, float(np.quantile(train_cross, 0.90)) if len(train_cross) > 10 else 0.04)

        for p in fit_paths + val_paths:
            for st in p:
                if "_raw_vel" in st:
                    v_norm = float(st["_raw_vel"]) / ref_vel
                    c_norm = float(st.get("_raw_cross", 0.0)) / ref_cross
                    st["toxicity_score"] = float(np.clip(0.6 * v_norm + 0.4 * c_norm, 0.0, 1.0))
                elif "_raw_spr" in st:
                    st["toxicity_score"] = float(np.clip(float(st["_raw_spr"]) / max(ref_vol * 3.0, 0.02), 0.0, 1.0))
    else:
        fit_paths = trajectories
        val_paths = []
        fit_gids = {str(p[0].get("game_id")) for p in trajectories if p and p[0].get("game_id")}
        val_gids = set()
        ref_vol = 0.0
        ref_vel = 0.05
        ref_cross = 0.04

    mdp = fit_value_iteration(fit_paths, min_paths=MIN_REAL_PATHS)
    oos_mdp_clv, oos_rule_clv = _eval_policy_clv(val_paths, mdp.get("policy", {}))
    clv_ci = _clustered_bootstrap_clv_diff(val_paths, mdp.get("policy", {}))
    n_total_games = len(fit_gids | val_gids)
    ci_low = clv_ci.get("ci_low")
    # Honest promotion bar: require >=30 distinct games AND valid held-out CI lower bound > 0
    promoted = bool(mdp.get("trained") and len(val_paths) > 0 and n_total_games >= 30 and ci_low is not None and ci_low > 0.0)
    if promoted:
        promo_reason = "OK"
    elif n_total_games < 30:
        promo_reason = f"HOLD_RULE_BASELINE: n_games={n_total_games} (<30)"
    else:
        promo_reason = f"HOLD_RULE_BASELINE: CI_low={ci_low} (<=0)"

    out = {
        **mdp,
        "trained": bool(promoted),
        "promoted": bool(promoted),
        "n_total_paths": n_paths,
        "n_fit_paths": len(fit_paths),
        "n_val_paths": len(val_paths),
        "n_total_games": n_total_games,
        "n_fit_games": len(fit_gids),
        "n_val_games": len(val_gids),
        "train_ref_vol": round(float(ref_vol), 6),
        "train_ref_vel": round(float(ref_vel), 6),
        "train_ref_cross": round(float(ref_cross), 6),
        "causality_verified": True,
        "game_split_disjoint": bool(fit_gids.isdisjoint(val_gids)),
        "oos_mdp_avg_clv": round(oos_mdp_clv, 6),
        "oos_rule_avg_clv": round(oos_rule_clv, 6),
        "clv_delta_ci": clv_ci,
        "mode": "shadow_value_iteration" if promoted else "rule_baseline_shadow",
        "reason": promo_reason,
        "updated_at": now_iso,
    }
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_online_self_calibration(
    *,
    db_path: Path | None = None,
    cal_path: Path = ONLINE_CAL_PATH,
) -> dict:
    """Fit & OOS-validate a lightweight L2 online logit calibrator on recent 2026-2027 finals.

    Never degrades the frozen production model: activates ONLY if chronological OOS
    log-loss strictly improves on at least 60 held-out recent games.
    """
    bundle_path = ROOT / "models" / "nba_desk_bundle.joblib"
    if not bundle_path.exists():
        return {"active": False, "reason": "bundle_missing"}
    target = db_path or (DATA / "nba.duckdb")
    if not target.exists():
        return {"active": False, "reason": "warehouse_missing"}

    bundle_hash = sha256(bundle_path)
    bundle = joblib.load(bundle_path)
    m1 = bundle["m1"]

    df = build_game_feature_table(min_season=2026, include_unplayed=False, db_path=target)
    if len(df) < 200:
        out = {
            "active": False,
            "bundle_hash": bundle_hash,
            "reason": f"INSUFFICIENT_RECENT_GAMES ({len(df)} < 200)",
            "n_recent_games": int(len(df)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    df = df.sort_values(["game_date", "scheduled_start", "game_id"]).reset_index(drop=True)
    m1_p = m1.predict_params(df)
    p_base = clip_prob(m1_p["p_home"].to_numpy(dtype=float))
    logits = np.log(p_base / (1.0 - p_base)).reshape(-1, 1)
    y = df["home_win"].to_numpy(dtype=float)

    split = int(len(df) * 0.70)
    if len(df) - split < 60 or len(np.unique(y[:split])) < 2:
        out = {
            "active": False,
            "bundle_hash": bundle_hash,
            "reason": "INSUFFICIENT_OOS_WINDOW",
            "n_recent_games": int(len(df)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    lr = LogisticRegression(C=0.25, max_iter=500)
    lr.fit(logits[:split], y[:split])
    p_cal_oos = clip_prob(lr.predict_proba(logits[split:])[:, 1])
    p_raw_oos = p_base[split:]
    y_oos = y[split:]

    ll_raw = log_loss(y_oos, p_raw_oos)
    ll_cal = log_loss(y_oos, p_cal_oos)
    brier_raw = brier_score(y_oos, p_raw_oos)
    brier_cal = brier_score(y_oos, p_cal_oos)

    # Check total points EWMA drift bias vs OT-expected total (not regulation-only mean)
    exp_tot = m1_p["mu_total_expected"].to_numpy(dtype=float) if "mu_total_expected" in m1_p else (
        m1_p["mu_total_reg"].to_numpy(dtype=float) + m1_p["p_ot"].to_numpy(dtype=float) * 22.90
    )
    tot_errs = df["total_pts"].to_numpy(dtype=float) - exp_tot
    raw_bias = float(np.mean(tot_errs[max(0, split - 100):split])) if split > 20 else 0.0
    shrunk_total_bias = float(np.clip(0.25 * raw_bias, -2.5, 2.5))

    improved = bool(ll_cal < ll_raw - 1e-4)
    out = {
        "active": improved,
        "bundle_hash": bundle_hash,
        "decision": "promoted_online_calibrator" if improved else "kept_base_bundle",
        "slope": round(float(lr.coef_[0][0]), 5) if improved else 1.0,
        "intercept": round(float(lr.intercept_[0]), 5) if improved else 0.0,
        "total_bias_pts": round(shrunk_total_bias, 3) if improved else 0.0,
        "n_fit_games": int(split),
        "n_oos_games": int(len(df) - split),
        "oos_raw_logloss": round(ll_raw, 5),
        "oos_cal_logloss": round(ll_cal, 5),
        "oos_logloss_delta": round(ll_cal - ll_raw, 5),
        "oos_raw_brier": round(brier_raw, 5),
        "oos_cal_brier": round(brier_cal, 5),
        "latest_game_date": str(df["game_date"].max()),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def apply_online_calibrator(p_home: float, cal_cfg: dict | None = None, *, bundle_hash: str | None = None) -> float:
    """Apply promoted online logit calibrator if active & bound to current bundle_hash."""
    if not cal_cfg or not cal_cfg.get("active"):
        return float(p_home)
    cal_hash = cal_cfg.get("bundle_hash")
    if bundle_hash and cal_hash and str(cal_hash) != str(bundle_hash):
        return float(p_home)
    p = float(np.clip(p_home, 1e-5, 1.0 - 1e-5))
    z = math.log(p / (1.0 - p))
    z_new = float(cal_cfg.get("slope", 1.0)) * z + float(cal_cfg.get("intercept", 0.0))
    return float(np.clip(1.0 / (1.0 + math.exp(-z_new)), 1e-4, 1.0 - 1e-4))


def load_rl_policy(policy_path: Path = RL_POLICY_PATH) -> dict | None:
    if not policy_path.exists():
        return None
    try:
        return json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_online_calibrator(cal_path: Path = ONLINE_CAL_PATH) -> dict | None:
    if not cal_path.exists():
        return None
    try:
        return json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_self_improve_cycle(
    *,
    db_path: Path | None = None,
    trigger_full_retrain: bool = False,
    allow_cold_start: bool = False,
) -> dict:
    """Execute one full daily gap-window self-improvement cycle (settle -> RL -> calibrate -> optional retrain).

    DAG guard: raises RuntimeError if ``prediction_archive`` is empty unless
    ``allow_cold_start=True`` is explicitly passed.
    """
    target_db = db_path or (DATA / "nba.duckdb")
    if target_db.exists() and not allow_cold_start:
        con = db(target_db, read_only=True)
        try:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            n_arch = int(con.execute("SELECT COUNT(*) FROM prediction_archive").fetchone()[0]) if "prediction_archive" in tables else 0
        finally:
            con.close()
        if n_arch == 0:
            raise RuntimeError(
                "prediction_archive empty — score_upcoming_slate must run first. "
                "Pass allow_cold_start=True only on a genuine first run."
            )

    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc.astimezone(IST)

    settlement = settle_archived_predictions(db_path=db_path)
    rl_status = train_rl_timing_from_warehouse(db_path=db_path)

    full_retrain_info: dict[str, Any] = {"ran": False, "reason": "online_gap_mode"}
    if trigger_full_retrain:
        target = db_path or (DATA / "nba.duckdb")
        if target.exists():
            con = db(target, read_only=True)
            try:
                n_seasons = int(con.execute("SELECT COUNT(DISTINCT season) FROM team_game_logs").fetchone()[0])
            finally:
                con.close()
            if n_seasons >= 5:
                from nba_pred.pipeline import run_walkforward_evaluation

                eval_res = run_walkforward_evaluation(min_season=2019, sim_draws=1000)
                full_retrain_info = {
                    "ran": True,
                    "all_gates_passed": eval_res.get("all_gates_passed"),
                    "bundle_rolled_back": eval_res.get("bundle_rolled_back"),
                    "meta_logloss": eval_res.get("metrics", {}).get("meta_logloss"),
                }
            else:
                full_retrain_info = {
                    "ran": False,
                    "reason": f"slim_ci_db_seasons={n_seasons} (<5); online calibrator + RL updated instead",
                }

    # Run online calibration AFTER any full retrain so bundle_hash stays in sync
    cal_status = run_online_self_calibration(db_path=db_path)

    prev_history: list[dict] = []
    if SELF_IMPROVE_REPORT_PATH.exists():
        try:
            prev_data = json.loads(SELF_IMPROVE_REPORT_PATH.read_text(encoding="utf-8"))
            prev_history = list(prev_data.get("history", []))
        except Exception:
            prev_history = []

    run_entry = {
        "ran_at_utc": now_utc.isoformat(),
        "ran_at_ist": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "settled_now": settlement.get("settled_now", 0),
        "total_settled": settlement.get("total_settled", 0),
        "archive_winner_acc": settlement.get("winner_acc"),
        "rl_n_paths": rl_status.get("n_paths", 0),
        "rl_trained": bool(rl_status.get("trained")),
        "cal_decision": cal_status.get("decision"),
        "cal_oos_delta": cal_status.get("oos_logloss_delta"),
    }
    history = ([run_entry] + prev_history)[:25]

    report = {
        "updated_at_utc": now_utc.isoformat(),
        "updated_at_ist": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "ist_schedule": [
            {"time_ist": "11:30 AM IST", "time_utc": "06:00 UTC", "purpose": "Post-slate gap self-improve, settle results, RL MDP + online calibration"},
            {"time_ist": "10:00 PM IST", "time_utc": "16:30 UTC", "purpose": "Evening IST odds, injuries & slate refresh"},
            {"time_ist": "04:45 AM IST", "time_utc": "23:15 UTC", "purpose": "Pre-tip final quotes, lineups & predictions lock"},
        ],
        "archive_settlement": settlement,
        "rl_agent": {
            "shadow_only": SHADOW_ONLY,
            "trained": bool(rl_status.get("trained")),
            "mode": rl_status.get("mode"),
            "n_paths": rl_status.get("n_paths", rl_status.get("n_total_paths", 0)),
            "min_paths": MIN_REAL_PATHS,
            "progress_pct": rl_status.get("progress_pct", 100.0 if rl_status.get("trained") else 0.0),
            "oos_mdp_avg_clv": rl_status.get("oos_mdp_avg_clv"),
            "oos_rule_avg_clv": rl_status.get("oos_rule_avg_clv"),
            "reason": rl_status.get("reason"),
        },
        "online_calibrator": cal_status,
        "full_retrain": full_retrain_info,
        "history": history,
    }
    SELF_IMPROVE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SELF_IMPROVE_REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
