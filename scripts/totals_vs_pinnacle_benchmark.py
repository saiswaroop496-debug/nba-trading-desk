"""Totals-vs-Pinnacle out-of-sample benchmark (M1 OT mixture vs power-devigged Pinnacle close).

Joins Pinnacle two-way Over/Under ``totals`` quotes in ``market_quotes`` to final scores in
``team_game_logs`` and scores ``M1RatingsMixtureModel.prob_over_mixture`` against Pinnacle
devigged close, plus paired game-clustered bootstrap 95% CI and out-of-sample λ test.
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

from nba_pred.audit import brier_score, log_loss
from nba_pred.features import build_game_feature_table
from scripts.cross_book_diagnostic import _pair_devig_book

DB_PATH = ROOT / "data" / "warehouse" / "nba.duckdb"
BUNDLE_PATH = ROOT / "models" / "nba_desk_bundle.joblib"
OUT_PATH = ROOT / "reports" / "totals_vs_pinnacle.json"


def _clustered_game_bootstrap(df: pd.DataFrame, *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    y = df["y_over"].to_numpy(dtype=float)
    pm = np.clip(df["model_p_over"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    pp = np.clip(df["pin_p_over"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    diff = (-(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm))) - (-(y * np.log(pp) + (1.0 - y) * np.log(1.0 - pp)))
    mean_d = float(np.mean(diff))
    groups = df.groupby("game_id").indices
    g_diffs = [diff[idxs] for idxs in groups.values()]
    if len(g_diffs) < 2:
        return {"mean_delta": round(mean_d, 6), "ci_low": None, "ci_high": None, "p_model_better": None}
    rng = np.random.default_rng(seed)
    boot = np.array([float(np.mean(np.concatenate([g_diffs[i] for i in rng.integers(0, len(g_diffs), size=len(g_diffs))]))) for _ in range(n_boot)])
    return {
        "mean_delta": round(mean_d, 6),
        "ci_low": round(float(np.percentile(boot, 2.5)), 6),
        "ci_high": round(float(np.percentile(boot, 97.5)), 6),
        "p_model_better": round(float(np.mean(boot < 0.0)), 4),
    }


def _fit_lambda_test(df: pd.DataFrame, *, l2_reg: float = 1.0, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Fit shrunk λ in logit(p_final) = logit(p_pin) + λ*(logit(p_model) - logit(p_pin)) with game-clustered CI."""
    from scipy.optimize import minimize

    if df.empty or df["game_id"].nunique() < 2:
        return {"lambda_hat": None, "ci_low": None, "ci_high": None, "interpretation": "insufficient_games"}

    y = df["y_over"].to_numpy(dtype=float)
    pm = np.clip(df["model_p_over"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
    pp = np.clip(df["pin_p_over"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
    lp = np.log(pp / (1.0 - pp))
    dlog = np.log(pm / (1.0 - pm)) - lp

    def _fit_one(yy: np.ndarray, lpp: np.ndarray, dl: np.ndarray) -> float:
        n_obs = max(len(yy), 1)

        def obj(lam_arr: np.ndarray) -> float:
            lam = float(lam_arr[0])
            z = np.clip(lpp + lam * dl, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-z))
            ll = -np.mean(yy * np.log(p + 1e-12) + (1.0 - yy) * np.log(1.0 - p + 1e-12))
            return float(ll + 0.5 * (l2_reg / n_obs) * (lam ** 2))

        res = minimize(obj, x0=np.array([0.0]), bounds=[(-1.0, 2.0)], method="L-BFGS-B")
        return float(res.x[0])

    lam_hat = _fit_one(y, lp, dlog)
    groups = df.groupby("game_id").indices
    g_idxs = list(groups.values())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, len(g_idxs), size=len(g_idxs))
        idx = np.concatenate([g_idxs[i] for i in pick])
        boots[b] = _fit_one(y[idx], lp[idx], dlog[idx])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    interp = (
        "incremental_signal" if lo > 0.0 else ("anti_informative" if hi < 0.0 else "indistinguishable_from_zero")
    )
    return {
        "lambda_hat": round(lam_hat, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
        "l2_reg": l2_reg,
        "interpretation": interp,
    }


def run_totals_benchmark(
    *,
    db_path: Path = DB_PATH,
    bundle_path: Path = BUNDLE_PATH,
    out_path: Path = OUT_PATH,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    if not db_path.exists() or not bundle_path.exists():
        return {"status": "missing_inputs", "updated_at": now_utc}

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        mq_df = con.execute(
            """
            SELECT q.game_id, q.bookmaker, q.market, q.period, q.selection,
                   q.player_name, q.line, q.decimal_price, q.source_updated_at, q.known_at,
                   ht.pts AS home_pts, awt.pts AS away_pts
            FROM market_quotes q
            JOIN games g ON g.game_id = q.game_id
            LEFT JOIN team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
            LEFT JOIN team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
            WHERE q.bookmaker = 'pinnacle'
              AND q.market = 'totals'
              AND q.period = 'full_game'
              AND COALESCE(q.is_live, FALSE) = FALSE
              AND (g.scheduled_start IS NULL OR q.known_at <= g.scheduled_start)
              AND q.line IS NOT NULL
              AND q.decimal_price > 1.01
            """
        ).df()
    finally:
        con.close()

    if mq_df.empty:
        res = {"status": "no_pinnacle_totals_quotes", "n_settled_quotes": 0, "n_settled_games": 0, "updated_at": now_utc}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    pin_paired = _pair_devig_book(mq_df, "pinnacle")
    if pin_paired.empty:
        res = {"status": "no_paired_pinnacle_totals", "n_settled_quotes": 0, "n_settled_games": 0, "updated_at": now_utc}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res
    over_rows = pin_paired[pin_paired["selection"].astype(str).str.lower() == "over"].copy()
    score_map = mq_df.drop_duplicates("game_id").set_index("game_id")[["home_pts", "away_pts"]]
    over_rows = over_rows.merge(score_map, left_on="game_id", right_index=True, how="left")
    pending = over_rows[over_rows["home_pts"].isna() | over_rows["away_pts"].isna()]
    settled = over_rows[over_rows["home_pts"].notna() & over_rows["away_pts"].notna()].copy()

    bundle = joblib.load(bundle_path)
    m1 = bundle["m1"]
    feat_df = build_game_feature_table(min_season=2026, include_unplayed=True, db_path=db_path)
    scored: list[dict[str, Any]] = []
    if not settled.empty and not feat_df.empty:
        sub_f = feat_df[feat_df["game_id"].astype(str).isin(set(settled["game_id"].astype(str)))].copy()
        if not sub_f.empty:
            m1_p = m1.predict_params(sub_f)
            sub_f["mu_tot_reg"] = m1_p["mu_total_reg"].to_numpy()
            sub_f["p_ot"] = m1_p["p_ot"].to_numpy()
            pmap = sub_f.drop_duplicates("game_id").set_index("game_id")[["mu_tot_reg", "p_ot"]].to_dict("index")
            for r in settled.itertuples():
                gid = str(r.game_id)
                if gid not in pmap:
                    continue
                actual = float(r.home_pts) + float(r.away_pts)
                line = float(r.line_key)
                if actual == line:
                    continue
                pm = float(
                    np.clip(
                        m1.prob_over_mixture(
                            np.array([pmap[gid]["mu_tot_reg"]]),
                            np.array([pmap[gid]["p_ot"]]),
                            np.array([line]),
                        )[0],
                        0.01,
                        0.99,
                    )
                )
                scored.append(
                    {
                        "game_id": gid,
                        "line": line,
                        "actual": actual,
                        "y_over": 1.0 if actual > line else 0.0,
                        "model_p_over": round(pm, 5),
                        "pin_p_over": round(float(r.pinnacle_fair), 5),
                    }
                )

    res: dict[str, Any] = {
        "updated_at": now_utc,
        "status": "active_benchmark" if scored else "awaiting_settlements",
        "n_paired_quotes": int(len(over_rows)),
        "n_pending_quotes": int(len(pending)),
        "n_pending_games": int(pending["game_id"].nunique()) if not pending.empty else 0,
        "n_settled_quotes": int(len(scored)),
        "n_settled_games": int(len({r["game_id"] for r in scored})),
    }
    if scored:
        sdf = pd.DataFrame(scored)
        y = sdf["y_over"].to_numpy(dtype=float)
        pm = sdf["model_p_over"].to_numpy(dtype=float)
        pp = sdf["pin_p_over"].to_numpy(dtype=float)
        res["overall"] = {
            "model_logloss": round(log_loss(y, pm), 5),
            "pinnacle_logloss": round(log_loss(y, pp), 5),
            "delta_logloss_model_minus_pin": round(log_loss(y, pm) - log_loss(y, pp), 5),
            "model_brier": round(brier_score(y, pm), 5),
            "pinnacle_brier": round(brier_score(y, pp), 5),
            "clustered_bootstrap": _clustered_game_bootstrap(sdf),
            "lambda_test": _fit_lambda_test(sdf),
        }
    else:
        res["overall"] = None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_totals_benchmark(), indent=2))
