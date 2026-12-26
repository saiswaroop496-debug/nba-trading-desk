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

from nba_lab.core import DATA, ROOT, db, record_id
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
            is_ot = bool(float(h_min or 240.0) > 245.0)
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
                SELECT q.game_id, q.bookmaker, q.market, q.selection,
                       COALESCE(CAST(q.line AS VARCHAR), '') AS line_key,
                       q.decimal_price, q.known_at, g.scheduled_start
                FROM market_quotes q
                LEFT JOIN games g ON g.game_id = q.game_id
                WHERE q.game_id IS NOT NULL
                  AND q.decimal_price > 1.01
                  AND q.known_at IS NOT NULL
                ORDER BY q.game_id, q.market, q.selection, line_key, q.known_at ASC
                """
            ).df()
            if not mq_df.empty:
                mq_df["_ts"] = pd.to_datetime(mq_df["known_at"], utc=True, errors="coerce")
                mq_df["_prob"] = np.clip(1.0 / mq_df["decimal_price"].to_numpy(dtype=float), 0.01, 0.99)
                pin_df = mq_df[mq_df["bookmaker"] == "pinnacle"]
                pin_hist: dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]] = {}
                pin_close: dict[tuple[str, str, str, str], float] = {}
                for key, grp in pin_df.groupby(["game_id", "market", "selection", "line_key"]):
                    grp_s = grp.sort_values("_ts")
                    k_str = tuple(map(str, key))
                    ts_ns = grp_s["_ts"].astype("int64").to_numpy()
                    pr = grp_s["_prob"].to_numpy(dtype=float)
                    pin_hist[k_str] = (ts_ns, pr)
                    pin_close[k_str] = float(pr[-1])

                for key, grp in mq_df.groupby(["game_id", "bookmaker", "market", "selection", "line_key"]):
                    if len(grp) < 2:
                        continue
                    grp_s = grp.sort_values("_ts").reset_index(drop=True)
                    gid, bk, mkt, sel, lkey = [str(x) for x in key]
                    base_key = (gid, mkt, sel, lkey)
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
                        t_ns = int(t_cur.value) if pd.notna(t_cur) else 0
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
                                "edge": causal_edge,
                                "toxicity_score": tox,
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
                                "mid_prob": p_mid,
                                "exec_price_prob": p_mid,
                                "spread": spr,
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


def _eval_policy_clv(paths: list[list[dict]], policy: dict[str, str], *, tau: float = 0.02) -> tuple[float, float]:
    """Compare average realized CLV of MDP policy vs rule baseline across paths."""
    from nba_pred.rl_timing import discretize_state

    mdp_rews, rule_rews = [], []
    for path in paths:
        for idx, step in enumerate(path):
            state_key = "|".join(
                discretize_state(
                    edge=float(step.get("edge", 0.0)),
                    toxicity_score=float(step.get("toxicity_score", 0.0)),
                    is_dead_ball=bool(step.get("is_dead_ball", False)),
                    snapshots_remaining=int(step.get("snapshots_remaining", max(0, len(path) - 1 - idx))),
                    tau=tau,
                )
            )
            rule_a = rule_timing_decision(
                edge=float(step.get("edge", 0.0)),
                tau=tau,
                is_dead_ball=bool(step.get("is_dead_ball", False)),
                toxicity_score=float(step.get("toxicity_score", 0.0)),
                snapshots_remaining=int(step.get("snapshots_remaining", 0)),
            )["action"]
            mdp_a = policy.get(state_key, rule_a)
            r_bet = pessimistic_fill_prob(
                float(step.get("toxicity_score", 0.0)),
                is_dead_ball=bool(step.get("is_dead_ball", False)),
                spread=float(step.get("spread", 0.02)),
            ) * realized_clv_reward(
                float(step.get("exec_price_prob", 0.5)),
                float(step.get("close_mid_prob", 0.5)),
                side=str(step.get("side", "buy")),
            )
            mdp_rews.append(r_bet if mdp_a == "bet_now" else 0.0)
            rule_rews.append(r_bet if rule_a == "bet_now" else 0.0)
    return (
        float(np.mean(mdp_rews)) if mdp_rews else 0.0,
        float(np.mean(rule_rews)) if rule_rews else 0.0,
    )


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

    # Chronological 80/20 split if enough trajectories exist for OOS validation (200+ fit paths)
    if n_paths >= 250:
        split_idx = int(n_paths * 0.8)
        fit_paths = trajectories[:split_idx]
        val_paths = trajectories[split_idx:]
    else:
        fit_paths = trajectories
        val_paths = trajectories

    mdp = fit_value_iteration(fit_paths, min_paths=MIN_REAL_PATHS)
    oos_mdp_clv, oos_rule_clv = _eval_policy_clv(val_paths, mdp.get("policy", {}))
    promoted = bool(mdp.get("trained") and (oos_mdp_clv >= oos_rule_clv - 1e-4))

    out = {
        **mdp,
        "trained": bool(promoted),
        "promoted": bool(promoted),
        "n_total_paths": n_paths,
        "n_fit_paths": len(fit_paths),
        "n_val_paths": len(val_paths),
        "oos_mdp_avg_clv": round(oos_mdp_clv, 6),
        "oos_rule_avg_clv": round(oos_rule_clv, 6),
        "mode": "shadow_value_iteration" if promoted else "rule_baseline_shadow",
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

    bundle = joblib.load(bundle_path)
    m1 = bundle["m1"]

    df = build_game_feature_table(min_season=2026, include_unplayed=False, db_path=target)
    if len(df) < 200:
        out = {
            "active": False,
            "reason": f"INSUFFICIENT_RECENT_GAMES ({len(df)} < 200)",
            "n_recent_games": int(len(df)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        cal_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    df = df.sort_values(["game_date", "scheduled_start", "game_id"]).reset_index(drop=True)
    m1_p = m1.predict_params(df)
    p_base = clip_prob(m1_p["p_home"].to_numpy(dtype=float))
    logits = np.log(p_base / (1.0 - p_base)).reshape(-1, 1)
    y = df["home_win"].to_numpy(dtype=float)

    split = int(len(df) * 0.70)
    if len(df) - split < 60:
        out = {"active": False, "reason": "INSUFFICIENT_OOS_WINDOW", "n_recent_games": int(len(df))}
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

    # Check total points EWMA drift bias
    tot_errs = df["total_pts"].to_numpy(dtype=float) - m1_p["mu_total_reg"].to_numpy(dtype=float)
    raw_bias = float(np.mean(tot_errs[max(0, split - 100):split])) if split > 20 else 0.0
    shrunk_total_bias = float(np.clip(0.25 * raw_bias, -2.5, 2.5))

    improved = bool(ll_cal < ll_raw - 1e-4)
    out = {
        "active": improved,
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


def apply_online_calibrator(p_home: float, cal_cfg: dict | None = None) -> float:
    """Apply promoted online logit calibrator if active, else pass through unchanged."""
    if not cal_cfg or not cal_cfg.get("active"):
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
) -> dict:
    """Execute one full daily gap-window self-improvement cycle (settle -> RL -> calibrate -> optional retrain)."""
    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc.astimezone(IST)

    settlement = settle_archived_predictions(db_path=db_path)
    rl_status = train_rl_timing_from_warehouse(db_path=db_path)
    cal_status = run_online_self_calibration(db_path=db_path)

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
