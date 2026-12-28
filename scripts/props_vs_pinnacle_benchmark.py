"""Props-vs-Pinnacle out-of-sample benchmark (fundamental XReg+Q9 vs power-devigged Pinnacle close).

Answers the single core question honestly:
  "Is the props model actually sharp against Pinnacle, or does it only beat a strawman Gaussian?"

Computes per-player-game log-loss, Brier score, and paired game-clustered bootstrap 95% CI
for ``model_logloss - pinnacle_logloss`` strictly on settled player-games with both Pinnacle
two-way Over/Under quotes and actual outcomes in ``player_game_logs``.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nba_pred.audit import brier_score, log_loss, paired_bootstrap_delta_logloss
from nba_pred.prop_context import build_prop_context
from nba_pred.props import build_upcoming_player_snapshots, predict_prop_prob_over
from scripts.cross_book_diagnostic import _PROP_TARGET_MAP, _norm_player_name, _pair_devig_book

DB_PATH = ROOT / "data" / "warehouse" / "nba.duckdb"
BUNDLE_PATH = ROOT / "models" / "nba_desk_bundle.joblib"
OUT_PATH = ROOT / "reports" / "props_vs_pinnacle.json"


def _clustered_game_bootstrap(
    df: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI for (model_logloss - pinnacle_logloss) clustered by game_id."""
    if df.empty:
        return {"mean_delta": None, "ci_low": None, "ci_high": None, "p_model_better": None}
    y = df["y_over"].to_numpy(dtype=float)
    pm = np.clip(df["model_p_over"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    pp = np.clip(df["pin_p_over"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    diff = (-(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm))) - (-(y * np.log(pp) + (1.0 - y) * np.log(1.0 - pp)))
    mean_d = float(np.mean(diff))

    groups = df.groupby("game_id").indices
    keys = list(groups.keys())
    if len(keys) < 2:
        return {"mean_delta": round(mean_d, 6), "ci_low": None, "ci_high": None, "p_model_better": None}

    rng = np.random.default_rng(seed)
    g_diffs = [diff[groups[k]] for k in keys]
    boot_means = np.empty(n_boot, dtype=float)
    n_g = len(g_diffs)
    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        vals = np.concatenate([g_diffs[i] for i in pick])
        boot_means[b] = float(np.mean(vals))
    return {
        "mean_delta": round(mean_d, 6),
        "ci_low": round(float(np.percentile(boot_means, 2.5)), 6),
        "ci_high": round(float(np.percentile(boot_means, 97.5)), 6),
        "p_model_better": round(float(np.mean(boot_means < 0.0)), 4),
    }


def run_benchmark(
    *,
    db_path: Path = DB_PATH,
    bundle_path: Path = BUNDLE_PATH,
    out_path: Path = OUT_PATH,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    if not db_path.exists():
        return {"status": "warehouse_missing", "updated_at": now_utc}

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "market_quotes" not in tables:
            return {"status": "no_market_quotes", "updated_at": now_utc}

        mq_df = con.execute(
            """
            SELECT q.game_id, q.bookmaker, q.market, q.period, q.selection,
                   q.player_name, q.line, q.decimal_price, q.source_updated_at, q.known_at,
                   g.game_date, g.home_team_id, g.away_team_id
            FROM market_quotes q
            JOIN games g ON g.game_id = q.game_id
            WHERE q.bookmaker = 'pinnacle'
              AND q.market IN ('player_players_points', 'player_players_points_assists_rebounds')
              AND COALESCE(q.period, 'full_game') = 'full_game'
              AND COALESCE(q.is_live, FALSE) = FALSE
              AND (g.scheduled_start IS NULL OR q.known_at <= g.scheduled_start)
              AND q.line IS NOT NULL
              AND q.decimal_price > 1.01
            """
        ).df()

        players_df = con.execute(
            """
            SELECT dp.player_id, dp.full_name, COALESCE(dp.is_active, FALSE) AS is_active
            FROM dim_players dp
            LEFT JOIN dim_teams dt ON dt.team_id = dp.team_id
            WHERE dp.full_name IS NOT NULL AND COALESCE(dp.player_id, '') NOT LIKE 'espn:%'
            ORDER BY COALESCE(dp.is_active, FALSE) DESC, (dt.team_id IS NOT NULL) DESC, dp.player_id DESC
            """
        ).df()
        pgl_df = con.execute(
            """
            SELECT game_id, CAST(game_date AS VARCHAR) AS game_date, player_id, pts, reb, ast, min
            FROM player_game_logs
            WHERE min > 0 AND pts IS NOT NULL
            """
        ).df()
    finally:
        con.close()

    if mq_df.empty:
        res = {"status": "no_pinnacle_prop_quotes", "n_pending_quotes": 0, "n_settled_quotes": 0, "updated_at": now_utc}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    pin_paired = _pair_devig_book(mq_df, "pinnacle")
    if pin_paired.empty:
        res = {"status": "no_paired_pinnacle_props", "n_pending_quotes": 0, "n_settled_quotes": 0, "updated_at": now_utc}
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    over_rows = pin_paired[pin_paired["selection"].astype(str).str.lower() == "over"].copy()
    name_to_pid: dict[str, str] = {}
    for pid, fn in zip(players_df["player_id"], players_df["full_name"]):
        nrm = _norm_player_name(fn)
        if nrm and nrm not in name_to_pid:
            name_to_pid[nrm] = str(pid)
    over_rows["norm_name"] = over_rows["player_key"].map(_norm_player_name)
    over_rows["player_id"] = over_rows["norm_name"].map(name_to_pid)

    gdate_map = mq_df.drop_duplicates("game_id").set_index("game_id")["game_date"].to_dict()
    over_rows["game_date"] = over_rows["game_id"].map(gdate_map)

    pgl_df = pgl_df.copy()
    pgl_df["pra"] = pgl_df["pts"].fillna(0) + pgl_df["reb"].fillna(0) + pgl_df["ast"].fillna(0)
    merged = over_rows.merge(
        pgl_df[["game_id", "player_id", "pts", "pra"]],
        on=["game_id", "player_id"],
        how="left",
    )

    matched = merged[merged["player_id"].notna()].copy()
    pending = matched[matched["pts"].isna()].copy()
    settled = matched[matched["pts"].notna()].copy()

    # Load props XReg+Q9 bundle and score settled rows using REAL ASOF prop_context + bimodal detector
    scored_rows: list[dict[str, Any]] = []
    if not settled.empty and bundle_path.exists():
        bundle = joblib.load(bundle_path)
        props_models = bundle.get("props_models", {})
        ctx_cache: dict[tuple[str, str], dict[str, Any]] = {}
        snap_cache: dict[tuple[str, str], pd.DataFrame] = {}
        recent_cache: dict[tuple[str, str], pd.DataFrame] = {}
        pgl_sorted = pgl_df.sort_values("game_date")

        for r in settled.itertuples():
            gid = str(r.game_id)
            pid = str(r.player_id)
            gdate = str(r.game_date)[:10]
            mkt = str(r.market)
            tgt = _PROP_TARGET_MAP.get(mkt)
            if not tgt or tgt not in props_models:
                continue
            actual = float(r.pts if tgt == "pts" else r.pra)
            line = float(r.line_key)
            if actual == line:
                continue  # push excluded

            ck = (gid, pid)
            if ck not in ctx_cache:
                try:
                    ctx = build_prop_context(gid, pid, db_path=db_path)
                except Exception:
                    continue
                ctx_cache[ck] = ctx
                snaps = build_upcoming_player_snapshots(
                    [pid],
                    as_of_date=ctx["game_date"],
                    is_home=ctx["is_home"],
                    opp_def_rating_ema10=ctx["opp_def_rating_ema10"],
                    expected_game_pace=ctx["expected_game_pace"],
                    expected_team_ortg=ctx["expected_team_ortg"],
                    rest_hours=ctx["rest_hours"],
                    is_b2b=ctx["is_b2b"],
                    delta_vacant_minutes=ctx["delta_vacant_minutes"],
                    is_playoff=ctx["is_playoff"],
                    min_season=2025,
                )
                if snaps.empty:
                    continue
                snap_cache[ck] = snaps.iloc[[0]]
                rec = pgl_sorted[(pgl_sorted["player_id"].astype(str) == pid) & (pgl_sorted["game_date"] < ctx["game_date"])].tail(12)
                recent_cache[ck] = rec

            if ck not in snap_cache:
                continue
            pred_info = predict_prop_prob_over(
                props_models[tgt],
                snap_cache[ck],
                line,
                recent_logs=recent_cache.get(ck),
                target=tgt,
            )
            scored_rows.append(
                {
                    "game_id": gid,
                    "game_date": gdate,
                    "player_id": pid,
                    "player_name": str(r.player_key),
                    "market": mkt,
                    "target": tgt,
                    "line": line,
                    "actual": actual,
                    "y_over": 1.0 if actual > line else 0.0,
                    "model_p_over": round(float(pred_info["p_over"]), 5),
                    "model_p_base": round(float(pred_info["p_base"]), 5),
                    "is_bimodal": bool(pred_info["is_bimodal"]),
                    "mixture_applied": bool(pred_info["mixture_applied"]),
                    "pin_p_over": round(float(r.pinnacle_fair), 5),
                    "delta_vacant_minutes": ctx_cache[ck]["delta_vacant_minutes"],
                }
            )

    res: dict[str, Any] = {
        "updated_at": now_utc,
        "status": "awaiting_settlements" if not scored_rows else "active_benchmark",
        "n_pinnacle_paired_over_quotes": int(len(over_rows)),
        "n_matched_to_player_id": int(len(matched)),
        "n_pending_quotes": int(len(pending)),
        "n_pending_games": int(pending["game_id"].nunique()) if not pending.empty else 0,
        "n_settled_quotes": int(len(scored_rows)),
        "n_settled_games": int(len({r["game_id"] for r in scored_rows})),
        "by_target": {},
    }

    if scored_rows:
        sdf = pd.DataFrame(scored_rows)
        y = sdf["y_over"].to_numpy(dtype=float)
        pm = sdf["model_p_over"].to_numpy(dtype=float)
        pp = sdf["pin_p_over"].to_numpy(dtype=float)
        from scripts.totals_vs_pinnacle_benchmark import _fit_lambda_test

        res["overall"] = {
            "n_quotes": int(len(sdf)),
            "n_games": int(sdf["game_id"].nunique()),
            "model_logloss": round(log_loss(y, pm), 5),
            "pinnacle_logloss": round(log_loss(y, pp), 5),
            "delta_logloss_model_minus_pin": round(log_loss(y, pm) - log_loss(y, pp), 5),
            "model_brier": round(brier_score(y, pm), 5),
            "pinnacle_brier": round(brier_score(y, pp), 5),
            "n_bimodal_applied": int(sdf["mixture_applied"].sum()),
            "clustered_bootstrap": _clustered_game_bootstrap(sdf),
            "lambda_test": _fit_lambda_test(sdf),
        }
        for tgt, tdf in sdf.groupby("target"):
            yt = tdf["y_over"].to_numpy(dtype=float)
            pmt = tdf["model_p_over"].to_numpy(dtype=float)
            ppt = tdf["pin_p_over"].to_numpy(dtype=float)
            res["by_target"][str(tgt)] = {
                "n_quotes": int(len(tdf)),
                "n_games": int(tdf["game_id"].nunique()),
                "model_logloss": round(log_loss(yt, pmt), 5),
                "pinnacle_logloss": round(log_loss(yt, ppt), 5),
                "delta_logloss_model_minus_pin": round(log_loss(yt, pmt) - log_loss(yt, ppt), 5),
                "clustered_bootstrap": _clustered_game_bootstrap(tdf),
            }
        res["sample_rows"] = scored_rows[:25]
    else:
        res["overall"] = None
        res["note"] = (
            f"{len(pending)} Pinnacle player-prop quotes across {pending['game_id'].nunique()} upcoming games "
            "are queued and awaiting final box scores."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
